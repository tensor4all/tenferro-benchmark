# CPU Linalg JVP/VJP Benchmark Results

- Target profile: `mac-cpu`
- tenferro-rs commit: `1ba9f33521691170c763dfce9b6c9bb56ca523c2`
- Benchmark commit: `d6cec71db99b06c18cedb6c1ed29639e47bfa54f`

Generated from the explicit runs below; each section retains its own provenance and thread settings.

## Threads: 1

Source report: `data/results/mac-cpu/cpu/einsum/20261128_172354/linalg_jvp_vjp_report.md`.


- Suite: `cpu/linalg_jvp_vjp`
- Target profile: `mac-cpu`
- Suite file: `benchmarks/cpu/einsum.yaml`
- Run metadata: `data/results/mac-cpu/cpu/einsum/20261128_172354/run.yaml`
- Timestamp: `2026-11-28T17:23:55.056266+00:00`

Latest run: `./scripts/run_all.sh 1`.

Derived from the CPU ops CSV under `data/results/mac-cpu/cpu/einsum/20261128_172354`.

- tenferro-rs commit: `1ba9f33521691170c763dfce9b6c9bb56ca523c2`

### CPU Information

- Model: `Apple M1 (Virtual)`
- Vendor: `Apple`
- Logical CPUs: `3`
- Physical CPUs: `3`
- Sockets: `1`
- Cores per socket: `3`
- Threads per core: `1`
- NUMA nodes: `1`
- Performance levels: `Standard: 3 physical / 3 logical (L1i 128 KiB, L1d 64 KiB, L2 4 MiB, 3 CPUs/L2)`
- Python platform: `macOS-26.7.2-arm64-arm-64bit-Mach-O`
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


- CSV: `data/results/mac-cpu/cpu/einsum/20261128_172354/cpu_ops_t1_20261128_172354.csv`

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
| large | `grad_sum_eigh_jvp` | f64 | 1 | `256x256` | 15.539 ± 1.049 | 16.153 ± 9.364 | 5.485 ± 0.291 | 7.318 ± 0.726 |
| large | `grad_sum_eigh_jvp` | f64 | 1 | `512x512` | 97.076 ± 21.069 | 68.949 ± 4.601 | 32.192 ± 0.662 | 42.303 ± 3.932 |
| large | `grad_sum_eigh_vjp` | f64 | 1 | `256x256` | 11.397 ± 2.579 | 18.019 ± 1.025 | 5.131 ± 0.088 | 7.911 ± 2.314 |
| large | `grad_sum_eigh_vjp` | f64 | 1 | `512x512` | 72.802 ± 6.177 | 73.790 ± 4.727 | 28.211 ± 0.100 | 42.754 ± 35.547 |
| large | `grad_sum_lu_jvp` | f64 | 1 | `256x256` | 10.715 ± 0.751 | 8.875 ± 7.527 | 2.219 ± 0.176 | 3.308 ± 0.192 |
| large | `grad_sum_lu_jvp` | f64 | 1 | `512x512` | 81.537 ± 12.879 | 35.742 ± 0.859 | 15.795 ± 1.198 | 22.876 ± 3.577 |
| large | `grad_sum_lu_vjp` | f64 | 1 | `256x256` | 9.006 ± 0.573 | 8.484 ± 3.672 | 1.184 ± 0.136 | 3.079 ± 0.292 |
| large | `grad_sum_lu_vjp` | f64 | 1 | `512x512` | 77.815 ± 7.486 | 38.571 ± 7.042 | 9.466 ± 1.230 | 19.735 ± 2.015 |
| large | `grad_sum_qr_jvp` | f64 | 1 | `256x256` | 13.998 ± 0.745 | 9.991 ± 1.338 | 2.752 ± 0.238 | 5.017 ± 0.116 |
| large | `grad_sum_qr_jvp` | f64 | 1 | `512x512` | 107.574 ± 2.539 | 63.767 ± 6.748 | 14.296 ± 1.293 | 31.257 ± 2.782 |
| large | `grad_sum_qr_vjp` | f64 | 1 | `256x256` | 12.554 ± 2.618 | 13.172 ± 5.853 | 2.423 ± 0.272 | 4.798 ± 0.299 |
| large | `grad_sum_qr_vjp` | f64 | 1 | `512x512` | 111.328 ± 20.823 | 58.998 ± 3.505 | 15.598 ± 0.751 | 39.844 ± 6.884 |
| large | `grad_sum_solve_jvp` | f64 | 1 | `256x256,rhs=1` | 1.142 ± 0.014 | 1.101 ± 0.863 | 0.494 ± 0.049 | 0.374 ± 0.049 |
| large | `grad_sum_solve_jvp` | f64 | 1 | `512x512,rhs=1` | 6.895 ± 0.160 | 6.773 ± 0.305 | 2.084 ± 0.151 | 1.626 ± 0.146 |
| large | `grad_sum_solve_vjp` | f64 | 1 | `256x256,rhs=1` | 0.798 ± 0.111 | 1.679 ± 3.463 | 0.545 ± 0.043 | 0.397 ± 0.058 |
| large | `grad_sum_solve_vjp` | f64 | 1 | `512x512,rhs=1` | 3.669 ± 0.222 | 6.702 ± 0.492 | 3.039 ± 0.197 | 1.479 ± 0.043 |
| large | `grad_sum_svd_s_jvp` | f64 | 1 | `256x256` | 27.540 ± 10.270 | 24.507 ± 1.810 | 10.986 ± 1.488 | 11.119 ± 0.093 |
| large | `grad_sum_svd_s_jvp` | f64 | 1 | `512x512` | 196.053 ± 17.741 | 143.616 ± 36.844 | 52.110 ± 2.619 | 82.154 ± 30.240 |
| large | `grad_sum_svd_s_vjp` | f64 | 1 | `256x256` | 14.266 ± 2.437 | 22.495 ± 0.651 | 9.413 ± 0.197 | 11.874 ± 0.872 |
| large | `grad_sum_svd_s_vjp` | f64 | 1 | `512x512` | 102.203 ± 6.429 | 137.626 ± 14.631 | 51.611 ± 6.768 | 80.636 ± 32.466 |
| small | `grad_sum_eigh_jvp` | f64 | 1 | `2x2` | 0.134 ± 0.075 | 0.017 ± 0.001 | 0.068 ± 0.002 | 0.011 ± 0.007 |
| small | `grad_sum_eigh_jvp` | f64 | 1 | `4x4` | 0.147 ± 0.029 | 0.021 ± 0.002 | 0.084 ± 0.023 | 0.011 ± 0.005 |
| small | `grad_sum_eigh_jvp` | f64 | 1 | `8x8` | 0.118 ± 0.016 | 0.029 ± 0.011 | 0.077 ± 0.007 | 0.009 ± 0.002 |
| small | `grad_sum_eigh_vjp` | f64 | 1 | `2x2` | 0.036 ± 0.015 | 0.017 ± 0.001 | 0.059 ± 0.008 | 0.010 ± 0.009 |
| small | `grad_sum_eigh_vjp` | f64 | 1 | `4x4` | 0.041 ± 0.002 | 0.021 ± 0.001 | 0.062 ± 0.005 | 0.013 ± 0.003 |
| small | `grad_sum_eigh_vjp` | f64 | 1 | `8x8` | 0.037 ± 0.005 | 0.027 ± 0.000 | 0.068 ± 0.021 | 0.010 ± 0.001 |
| small | `grad_sum_lu_jvp` | f64 | 1 | `2x2` | 0.684 ± 0.171 | 0.022 ± 0.001 | 0.323 ± 0.192 | 0.009 ± 0.002 |
| small | `grad_sum_lu_jvp` | f64 | 1 | `4x4` | 0.439 ± 0.049 | 0.022 ± 0.001 | 0.105 ± 0.006 | 0.010 ± 0.001 |
| small | `grad_sum_lu_jvp` | f64 | 1 | `8x8` | 0.348 ± 0.039 | 0.022 ± 0.000 | 0.107 ± 0.009 | 0.006 ± 0.002 |
| small | `grad_sum_lu_vjp` | f64 | 1 | `2x2` | 0.108 ± 0.067 | 0.019 ± 0.000 | 0.099 ± 0.260 | 0.010 ± 0.005 |
| small | `grad_sum_lu_vjp` | f64 | 1 | `4x4` | 0.088 ± 0.054 | 0.021 ± 0.011 | 0.081 ± 0.004 | 0.009 ± 0.002 |
| small | `grad_sum_lu_vjp` | f64 | 1 | `8x8` | 0.093 ± 0.102 | 0.025 ± 0.011 | 0.086 ± 0.005 | 0.009 ± 0.007 |
| small | `grad_sum_qr_jvp` | f64 | 1 | `2x2` | 0.897 ± 0.434 | 0.028 ± 0.001 | 0.077 ± 0.002 | 0.013 ± 0.006 |
| small | `grad_sum_qr_jvp` | f64 | 1 | `4x4` | 0.532 ± 0.225 | 0.031 ± 0.022 | 0.078 ± 0.003 | 0.014 ± 0.006 |
| small | `grad_sum_qr_jvp` | f64 | 1 | `8x8` | 0.522 ± 0.431 | 0.037 ± 0.005 | 0.081 ± 0.003 | 0.010 ± 0.001 |
| small | `grad_sum_qr_vjp` | f64 | 1 | `2x2` | 0.067 ± 0.004 | 0.031 ± 0.006 | 0.078 ± 0.003 | 0.010 ± 0.003 |
| small | `grad_sum_qr_vjp` | f64 | 1 | `4x4` | 0.080 ± 0.006 | 0.041 ± 0.015 | 0.106 ± 0.042 | 0.012 ± 0.004 |
| small | `grad_sum_qr_vjp` | f64 | 1 | `8x8` | 0.102 ± 0.047 | 0.031 ± 0.012 | 0.102 ± 0.034 | 0.006 ± 0.006 |
| small | `grad_sum_solve_jvp` | f64 | 1 | `2x2,rhs=1` | 0.082 ± 0.024 | 0.017 ± 0.002 | 0.181 ± 0.083 | 0.009 ± 0.005 |
| small | `grad_sum_solve_jvp` | f64 | 1 | `4x4,rhs=1` | 0.086 ± 0.007 | 0.021 ± 0.010 | 0.172 ± 0.040 | 0.008 ± 0.002 |
| small | `grad_sum_solve_jvp` | f64 | 1 | `8x8,rhs=1` | 0.133 ± 0.033 | 0.017 ± 0.006 | 0.159 ± 0.041 | 0.009 ± 0.002 |
| small | `grad_sum_solve_vjp` | f64 | 1 | `2x2,rhs=1` | 0.069 ± 0.076 | 0.016 ± 0.001 | 0.127 ± 0.121 | 0.010 ± 0.001 |
| small | `grad_sum_solve_vjp` | f64 | 1 | `4x4,rhs=1` | 0.039 ± 0.003 | 0.016 ± 0.001 | 0.076 ± 0.008 | 0.013 ± 0.008 |
| small | `grad_sum_solve_vjp` | f64 | 1 | `8x8,rhs=1` | 0.090 ± 0.051 | 0.018 ± 0.011 | 0.080 ± 0.026 | 0.009 ± 0.002 |
| small | `grad_sum_svd_s_jvp` | f64 | 1 | `2x2` | 0.153 ± 0.027 | 0.013 ± 0.000 | 0.118 ± 0.018 | 0.011 ± 0.003 |
| small | `grad_sum_svd_s_jvp` | f64 | 1 | `4x4` | 0.108 ± 0.011 | 0.016 ± 0.001 | 0.102 ± 0.018 | 0.021 ± 0.008 |
| small | `grad_sum_svd_s_jvp` | f64 | 1 | `8x8` | 0.103 ± 0.028 | 0.026 ± 0.003 | 0.109 ± 0.005 | 0.027 ± 0.011 |
| small | `grad_sum_svd_s_vjp` | f64 | 1 | `2x2` | 0.073 ± 0.056 | 0.012 ± 0.000 | 0.066 ± 0.009 | 0.021 ± 0.011 |
| small | `grad_sum_svd_s_vjp` | f64 | 1 | `4x4` | 0.040 ± 0.022 | 0.021 ± 0.008 | 0.066 ± 0.003 | 0.015 ± 0.002 |
| small | `grad_sum_svd_s_vjp` | f64 | 1 | `8x8` | 0.086 ± 0.018 | 0.025 ± 0.000 | 0.070 ± 0.002 | 0.020 ± 0.002 |

### Loss Definitions

- `grad_sum_eigh`: loss = sum(eigenvalues); w.r.t. SPD input matrix A
- `grad_sum_lu`: loss = sum(L) + sum(U); w.r.t. input matrix A
- `grad_sum_qr`: loss = sum(Q) + sum(R); w.r.t. input matrix A
- `grad_sum_solve`: loss = sum(solve(A, b)); w.r.t. input matrix A (rhs fixed)
- `grad_sum_svd_s`: loss = sum(singular values); w.r.t. input matrix A

## Threads: 4

Source report: `data/results/mac-cpu/cpu/einsum/20261128_180552/linalg_jvp_vjp_report.md`.


- Suite: `cpu/linalg_jvp_vjp`
- Target profile: `mac-cpu`
- Suite file: `benchmarks/cpu/einsum.yaml`
- Run metadata: `data/results/mac-cpu/cpu/einsum/20261128_180552/run.yaml`
- Timestamp: `2026-11-28T18:05:52.493977+00:00`

Latest run: `./scripts/run_all.sh 4`.

Derived from the CPU ops CSV under `data/results/mac-cpu/cpu/einsum/20261128_180552`.

- tenferro-rs commit: `1ba9f33521691170c763dfce9b6c9bb56ca523c2`

### CPU Information

- Model: `Apple M1 (Virtual)`
- Vendor: `Apple`
- Logical CPUs: `3`
- Physical CPUs: `3`
- Sockets: `1`
- Cores per socket: `3`
- Threads per core: `1`
- NUMA nodes: `1`
- Performance levels: `Standard: 3 physical / 3 logical (L1i 128 KiB, L1d 64 KiB, L2 4 MiB, 3 CPUs/L2)`
- Python platform: `macOS-26.7.2-arm64-arm-64bit-Mach-O`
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


- CSV: `data/results/mac-cpu/cpu/einsum/20261128_180552/cpu_ops_t4_20261128_180552.csv`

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
| large | `grad_sum_eigh_jvp` | f64 | 4 | `256x256` | 28.483 ± 4.859 | 15.832 ± 4.854 | 6.041 ± 0.276 | 6.532 ± 1.388 |
| large | `grad_sum_eigh_jvp` | f64 | 4 | `512x512` | 131.967 ± 16.818 | 87.008 ± 8.675 | 33.862 ± 10.153 | 39.596 ± 8.232 |
| large | `grad_sum_eigh_vjp` | f64 | 4 | `256x256` | 15.167 ± 2.565 | 15.787 ± 5.631 | 6.076 ± 1.154 | 7.690 ± 4.852 |
| large | `grad_sum_eigh_vjp` | f64 | 4 | `512x512` | 65.040 ± 6.994 | 82.200 ± 16.941 | 30.865 ± 10.546 | 35.967 ± 2.400 |
| large | `grad_sum_lu_jvp` | f64 | 4 | `256x256` | 15.636 ± 1.474 | 6.111 ± 2.303 | 5.098 ± 2.559 | 4.580 ± 1.400 |
| large | `grad_sum_lu_jvp` | f64 | 4 | `512x512` | 74.656 ± 16.534 | 41.369 ± 7.454 | 28.927 ± 8.486 | 13.118 ± 1.925 |
| large | `grad_sum_lu_vjp` | f64 | 4 | `256x256` | 17.085 ± 12.767 | 8.236 ± 5.493 | 2.638 ± 0.541 | 2.156 ± 0.554 |
| large | `grad_sum_lu_vjp` | f64 | 4 | `512x512` | 58.522 ± 6.333 | 34.611 ± 11.692 | 19.670 ± 5.033 | 10.948 ± 3.178 |
| large | `grad_sum_qr_jvp` | f64 | 4 | `256x256` | 21.422 ± 4.985 | 10.597 ± 7.542 | 3.836 ± 0.881 | 3.455 ± 0.147 |
| large | `grad_sum_qr_jvp` | f64 | 4 | `512x512` | 96.565 ± 7.972 | 56.755 ± 3.888 | 14.757 ± 1.074 | 17.442 ± 5.628 |
| large | `grad_sum_qr_vjp` | f64 | 4 | `256x256` | 15.367 ± 2.958 | 10.032 ± 2.443 | 3.335 ± 0.341 | 4.366 ± 1.615 |
| large | `grad_sum_qr_vjp` | f64 | 4 | `512x512` | 76.323 ± 6.498 | 56.433 ± 7.623 | 18.044 ± 3.526 | 30.691 ± 10.525 |
| large | `grad_sum_solve_jvp` | f64 | 4 | `256x256,rhs=1` | 2.563 ± 0.247 | 2.680 ± 1.760 | 0.727 ± 0.873 | 0.390 ± 0.031 |
| large | `grad_sum_solve_jvp` | f64 | 4 | `512x512,rhs=1` | 10.895 ± 2.735 | 6.835 ± 1.364 | 2.615 ± 0.586 | 1.503 ± 0.234 |
| large | `grad_sum_solve_vjp` | f64 | 4 | `256x256,rhs=1` | 1.278 ± 1.071 | 1.954 ± 2.002 | 0.946 ± 0.365 | 0.710 ± 0.238 |
| large | `grad_sum_solve_vjp` | f64 | 4 | `512x512,rhs=1` | 4.573 ± 0.975 | 7.268 ± 1.797 | 4.124 ± 0.711 | 1.315 ± 0.020 |
| large | `grad_sum_svd_s_jvp` | f64 | 4 | `256x256` | 40.812 ± 10.940 | 33.941 ± 15.302 | 10.169 ± 0.534 | 10.413 ± 1.140 |
| large | `grad_sum_svd_s_jvp` | f64 | 4 | `512x512` | 292.231 ± 34.078 | 153.894 ± 31.129 | 73.277 ± 13.103 | 63.518 ± 13.269 |
| large | `grad_sum_svd_s_vjp` | f64 | 4 | `256x256` | 20.492 ± 1.545 | 26.920 ± 6.784 | 9.363 ± 2.132 | 9.454 ± 0.252 |
| large | `grad_sum_svd_s_vjp` | f64 | 4 | `512x512` | 138.178 ± 19.897 | 124.185 ± 12.118 | 59.277 ± 7.385 | 58.635 ± 2.812 |
| small | `grad_sum_eigh_jvp` | f64 | 4 | `2x2` | 0.145 ± 0.045 | 0.025 ± 0.009 | 0.087 ± 0.078 | 0.008 ± 0.004 |
| small | `grad_sum_eigh_jvp` | f64 | 4 | `4x4` | 0.182 ± 0.109 | 0.022 ± 0.013 | 0.090 ± 0.019 | 0.010 ± 0.000 |
| small | `grad_sum_eigh_jvp` | f64 | 4 | `8x8` | 0.142 ± 0.021 | 0.039 ± 0.009 | 0.085 ± 0.001 | 0.018 ± 0.009 |
| small | `grad_sum_eigh_vjp` | f64 | 4 | `2x2` | 0.048 ± 0.016 | 0.027 ± 0.011 | 0.066 ± 0.037 | 0.008 ± 0.001 |
| small | `grad_sum_eigh_vjp` | f64 | 4 | `4x4` | 0.048 ± 0.008 | 0.027 ± 0.008 | 0.081 ± 0.041 | 0.010 ± 0.001 |
| small | `grad_sum_eigh_vjp` | f64 | 4 | `8x8` | 0.048 ± 0.024 | 0.037 ± 0.012 | 0.075 ± 0.024 | 0.020 ± 0.004 |
| small | `grad_sum_lu_jvp` | f64 | 4 | `2x2` | 0.751 ± 0.234 | 0.049 ± 0.016 | 0.390 ± 0.231 | 0.008 ± 0.004 |
| small | `grad_sum_lu_jvp` | f64 | 4 | `4x4` | 0.554 ± 1.046 | 0.033 ± 0.016 | 0.325 ± 0.032 | 0.009 ± 0.001 |
| small | `grad_sum_lu_jvp` | f64 | 4 | `8x8` | 0.479 ± 0.113 | 0.027 ± 0.004 | 0.466 ± 0.292 | 0.006 ± 0.002 |
| small | `grad_sum_lu_vjp` | f64 | 4 | `2x2` | 0.149 ± 0.056 | 0.028 ± 0.030 | 0.148 ± 0.032 | 0.008 ± 0.000 |
| small | `grad_sum_lu_vjp` | f64 | 4 | `4x4` | 0.087 ± 0.033 | 0.020 ± 0.006 | 0.261 ± 0.109 | 0.009 ± 0.001 |
| small | `grad_sum_lu_vjp` | f64 | 4 | `8x8` | 0.149 ± 0.036 | 0.029 ± 0.002 | 0.238 ± 0.028 | 0.006 ± 0.000 |
| small | `grad_sum_qr_jvp` | f64 | 4 | `2x2` | 0.804 ± 0.378 | 0.037 ± 0.015 | 0.173 ± 0.019 | 0.008 ± 0.002 |
| small | `grad_sum_qr_jvp` | f64 | 4 | `4x4` | 0.743 ± 0.431 | 0.046 ± 0.039 | 0.338 ± 0.288 | 0.010 ± 0.002 |
| small | `grad_sum_qr_jvp` | f64 | 4 | `8x8` | 0.479 ± 0.059 | 0.038 ± 0.004 | 0.143 ± 0.016 | 0.013 ± 0.009 |
| small | `grad_sum_qr_vjp` | f64 | 4 | `2x2` | 0.129 ± 0.032 | 0.034 ± 0.013 | 0.203 ± 0.088 | 0.008 ± 0.000 |
| small | `grad_sum_qr_vjp` | f64 | 4 | `4x4` | 0.114 ± 0.085 | 0.054 ± 0.013 | 0.379 ± 0.240 | 0.010 ± 0.001 |
| small | `grad_sum_qr_vjp` | f64 | 4 | `8x8` | 0.136 ± 0.031 | 0.045 ± 0.003 | 0.190 ± 0.060 | 0.008 ± 0.001 |
| small | `grad_sum_solve_jvp` | f64 | 4 | `2x2,rhs=1` | 0.173 ± 0.078 | 0.029 ± 0.011 | 0.264 ± 0.262 | 0.008 ± 0.001 |
| small | `grad_sum_solve_jvp` | f64 | 4 | `4x4,rhs=1` | 0.081 ± 0.004 | 0.017 ± 0.002 | 0.207 ± 0.048 | 0.008 ± 0.001 |
| small | `grad_sum_solve_jvp` | f64 | 4 | `8x8,rhs=1` | 0.124 ± 0.068 | 0.022 ± 0.002 | 0.159 ± 0.013 | 0.008 ± 0.002 |
| small | `grad_sum_solve_vjp` | f64 | 4 | `2x2,rhs=1` | 0.077 ± 0.068 | 0.022 ± 0.005 | 0.106 ± 0.075 | 0.008 ± 0.000 |
| small | `grad_sum_solve_vjp` | f64 | 4 | `4x4,rhs=1` | 0.050 ± 0.020 | 0.027 ± 0.010 | 0.087 ± 0.007 | 0.010 ± 0.001 |
| small | `grad_sum_solve_vjp` | f64 | 4 | `8x8,rhs=1` | 0.054 ± 0.012 | 0.023 ± 0.014 | 0.076 ± 0.001 | 0.010 ± 0.003 |
| small | `grad_sum_svd_s_jvp` | f64 | 4 | `2x2` | 0.142 ± 0.043 | 0.015 ± 0.002 | 0.098 ± 0.128 | 0.009 ± 0.000 |
| small | `grad_sum_svd_s_jvp` | f64 | 4 | `4x4` | 0.177 ± 0.087 | 0.029 ± 0.006 | 0.110 ± 0.018 | 0.011 ± 0.000 |
| small | `grad_sum_svd_s_jvp` | f64 | 4 | `8x8` | 0.142 ± 0.009 | 0.030 ± 0.007 | 0.111 ± 0.013 | 0.019 ± 0.002 |
| small | `grad_sum_svd_s_vjp` | f64 | 4 | `2x2` | 0.073 ± 0.011 | 0.016 ± 0.006 | 0.066 ± 0.014 | 0.010 ± 0.001 |
| small | `grad_sum_svd_s_vjp` | f64 | 4 | `4x4` | 0.078 ± 0.042 | 0.016 ± 0.005 | 0.084 ± 0.015 | 0.013 ± 0.002 |
| small | `grad_sum_svd_s_vjp` | f64 | 4 | `8x8` | 0.069 ± 0.033 | 0.028 ± 0.002 | 0.071 ± 0.002 | 0.021 ± 0.001 |

### Loss Definitions

- `grad_sum_eigh`: loss = sum(eigenvalues); w.r.t. SPD input matrix A
- `grad_sum_lu`: loss = sum(L) + sum(U); w.r.t. input matrix A
- `grad_sum_qr`: loss = sum(Q) + sum(R); w.r.t. input matrix A
- `grad_sum_solve`: loss = sum(solve(A, b)); w.r.t. input matrix A (rhs fixed)
- `grad_sum_svd_s`: loss = sum(singular values); w.r.t. input matrix A
