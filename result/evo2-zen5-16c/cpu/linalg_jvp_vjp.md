# CPU Linalg JVP/VJP Benchmark Results

- Target profile: `evo2-zen5-16c`
- tenferro-rs commit: `d87a554ba64117525dd5c2415b373f8ebd09891c`
- Benchmark commit: `dbd9363376bb7a02fe707553adf3a41af665ea6a`

Generated from the explicit runs below; each section retains its own provenance and thread settings.

## Threads: 1

Source report: `data/results/evo2-zen5-16c/cpu/einsum/20261212_121319/linalg_jvp_vjp_report.md`.


- Suite: `cpu/linalg_jvp_vjp`
- Target profile: `evo2-zen5-16c`
- Suite file: `benchmarks/cpu/einsum.yaml`
- Run metadata: `data/results/evo2-zen5-16c/cpu/einsum/20261212_121319/run.yaml`
- Timestamp: `2026-12-12T03:13:19.578171+00:00`

Latest run: `./scripts/run_all.sh 1`.

Derived from the CPU ops CSV under `data/results/evo2-zen5-16c/cpu/einsum/20261212_121319`.

- tenferro-rs commit: `d87a554ba64117525dd5c2415b373f8ebd09891c`

### CPU Information

- Model: `AMD RYZEN AI MAX+ 395 w/ Radeon 8060S`
- Vendor: `AuthenticAMD`
- Logical CPUs: `16`
- Sockets: `1`
- Cores per socket: `16`
- Threads per core: `1`
- NUMA nodes: `1`
- Transparent huge pages: `madvise (always [madvise] never)`
- Transparent huge page defrag: `madvise (always defer defer+madvise [madvise] never)`
- Python platform: `Linux-7.0.0-44-generic-x86_64-with-glibc2.39`
- L3 domains (shared CPUs): `0-7; 8-15`
- CPU boost: `disabled`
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

- PyTorch: BLAS provider `mkl`, version `2.12.0+cpu`, BLAS_INFO `mkl`, LAPACK_INFO `mkl`
  - linked BLAS/LAPACK libs: `/home/shinaoka/work/tenferro-evo2-0.12/tenferro-benchmark/.venv/lib/python3.12/site-packages/torch/lib/libgomp.so.1`
- JAX: dot backend `xla_cpu`, version `0.10.1`, jaxlib `0.10.1`, default backend `cpu`, LAPACK provider `none_detected`


- CSV: `data/results/evo2-zen5-16c/cpu/einsum/20261212_121319/cpu_ops_t1_20261212_121319.csv`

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
| large | `grad_sum_eigh_jvp` | f64 | 1 | `1024x1024` | 353.440 ± 0.756 | 251.046 ± 0.553 | 446.774 ± 4.712 | 291.317 ± 0.582 |
| large | `grad_sum_eigh_jvp` | f64 | 1 | `256x256` | 11.672 ± 0.019 | 9.414 ± 0.020 | 9.390 ± 0.017 | 7.011 ± 0.050 |
| large | `grad_sum_eigh_jvp` | f64 | 1 | `512x512` | 59.878 ± 0.241 | 46.466 ± 0.404 | 69.106 ± 0.249 | 48.483 ± 0.125 |
| large | `grad_sum_eigh_vjp` | f64 | 1 | `1024x1024` | 222.216 ± 14.043 | 249.487 ± 0.287 | 320.992 ± 0.377 | 295.682 ± 3.243 |
| large | `grad_sum_eigh_vjp` | f64 | 1 | `256x256` | 6.309 ± 0.016 | 9.359 ± 0.016 | 7.588 ± 0.012 | 7.058 ± 0.024 |
| large | `grad_sum_eigh_vjp` | f64 | 1 | `512x512` | 34.369 ± 0.058 | 46.266 ± 0.078 | 51.417 ± 0.060 | 48.258 ± 0.242 |
| large | `grad_sum_lu_jvp` | f64 | 1 | `1024x1024` | 273.751 ± 9.557 | 131.729 ± 0.067 | 604.182 ± 6.596 | 214.289 ± 0.654 |
| large | `grad_sum_lu_jvp` | f64 | 1 | `256x256` | 5.285 ± 0.012 | 2.847 ± 0.002 | 9.245 ± 0.015 | 3.877 ± 0.008 |
| large | `grad_sum_lu_jvp` | f64 | 1 | `512x512` | 36.677 ± 0.331 | 18.193 ± 0.097 | 86.801 ± 0.755 | 31.788 ± 0.041 |
| large | `grad_sum_lu_vjp` | f64 | 1 | `1024x1024` | 288.790 ± 2.179 | 157.023 ± 0.285 | 299.863 ± 5.627 | 214.118 ± 72.377 |
| large | `grad_sum_lu_vjp` | f64 | 1 | `256x256` | 4.869 ± 0.013 | 3.029 ± 0.021 | 4.917 ± 0.013 | 3.902 ± 0.027 |
| large | `grad_sum_lu_vjp` | f64 | 1 | `512x512` | 36.687 ± 0.039 | 22.122 ± 0.120 | 44.101 ± 1.331 | 30.464 ± 0.050 |
| large | `grad_sum_qr_jvp` | f64 | 1 | `1024x1024` | 416.224 ± 0.519 | 223.690 ± 1.039 | 391.397 ± 9.999 | 280.530 ± 2.041 |
| large | `grad_sum_qr_jvp` | f64 | 1 | `256x256` | 7.526 ± 0.026 | 4.753 ± 0.045 | 6.991 ± 0.010 | 5.440 ± 0.019 |
| large | `grad_sum_qr_jvp` | f64 | 1 | `512x512` | 56.576 ± 4.848 | 32.486 ± 0.018 | 63.778 ± 0.375 | 39.517 ± 0.038 |
| large | `grad_sum_qr_vjp` | f64 | 1 | `1024x1024` | 371.401 ± 4.125 | 222.417 ± 0.304 | 382.648 ± 6.152 | 309.220 ± 5.601 |
| large | `grad_sum_qr_vjp` | f64 | 1 | `256x256` | 5.860 ± 0.069 | 4.689 ± 0.036 | 7.031 ± 0.018 | 5.551 ± 0.020 |
| large | `grad_sum_qr_vjp` | f64 | 1 | `512x512` | 47.799 ± 0.023 | 32.797 ± 0.128 | 64.637 ± 0.857 | 44.099 ± 0.034 |
| large | `grad_sum_solve_jvp` | f64 | 1 | `1024x1024,rhs=1` | 25.243 ± 0.031 | 23.762 ± 0.020 | 41.131 ± 0.778 | 18.699 ± 0.021 |
| large | `grad_sum_solve_jvp` | f64 | 1 | `256x256,rhs=1` | 0.756 ± 0.003 | 0.664 ± 0.003 | 0.896 ± 0.013 | 0.525 ± 0.001 |
| large | `grad_sum_solve_jvp` | f64 | 1 | `512x512,rhs=1` | 3.713 ± 0.004 | 3.573 ± 0.012 | 6.096 ± 0.020 | 3.398 ± 0.009 |
| large | `grad_sum_solve_vjp` | f64 | 1 | `1024x1024,rhs=1` | 12.406 ± 0.071 | 22.841 ± 0.028 | 67.651 ± 1.055 | 18.614 ± 0.009 |
| large | `grad_sum_solve_vjp` | f64 | 1 | `256x256,rhs=1` | 0.411 ± 0.002 | 0.668 ± 0.003 | 1.311 ± 0.006 | 0.514 ± 0.001 |
| large | `grad_sum_solve_vjp` | f64 | 1 | `512x512,rhs=1` | 1.966 ± 0.007 | 3.552 ± 0.004 | 9.866 ± 0.013 | 3.418 ± 0.035 |
| large | `grad_sum_svd_s_jvp` | f64 | 1 | `1024x1024` | 766.203 ± 4.152 | 574.993 ± 1.481 | 870.750 ± 12.096 | 580.905 ± 1.717 |
| large | `grad_sum_svd_s_jvp` | f64 | 1 | `256x256` | 19.304 ± 0.018 | 15.208 ± 0.038 | 17.116 ± 0.020 | 12.391 ± 0.037 |
| large | `grad_sum_svd_s_jvp` | f64 | 1 | `512x512` | 124.669 ± 0.700 | 95.211 ± 0.375 | 136.546 ± 1.080 | 101.523 ± 2.467 |
| large | `grad_sum_svd_s_vjp` | f64 | 1 | `1024x1024` | 407.503 ± 2.780 | 576.796 ± 2.242 | 664.171 ± 11.109 | 610.757 ± 7.551 |
| large | `grad_sum_svd_s_vjp` | f64 | 1 | `256x256` | 10.073 ± 0.083 | 15.228 ± 0.026 | 14.304 ± 0.018 | 12.411 ± 0.009 |
| large | `grad_sum_svd_s_vjp` | f64 | 1 | `512x512` | 64.399 ± 0.121 | 92.588 ± 0.124 | 116.097 ± 1.948 | 100.340 ± 1.258 |
| small | `grad_sum_eigh_jvp` | f64 | 1 | `16x16` | 0.128 ± 0.001 | 0.055 ± 0.000 | 0.101 ± 0.001 | 0.027 ± 0.000 |
| small | `grad_sum_eigh_jvp` | f64 | 1 | `2x2` | 0.086 ± 0.000 | 0.019 ± 0.000 | 0.078 ± 0.001 | 0.008 ± 0.000 |
| small | `grad_sum_eigh_jvp` | f64 | 1 | `32x32` | 0.244 ± 0.001 | 0.154 ± 0.000 | 0.163 ± 0.004 | 0.086 ± 0.001 |
| small | `grad_sum_eigh_jvp` | f64 | 1 | `4x4` | 0.089 ± 0.000 | 0.021 ± 0.000 | 0.081 ± 0.002 | 0.010 ± 0.000 |
| small | `grad_sum_eigh_jvp` | f64 | 1 | `8x8` | 0.099 ± 0.001 | 0.029 ± 0.000 | 0.086 ± 0.002 | 0.011 ± 0.000 |
| small | `grad_sum_eigh_vjp` | f64 | 1 | `16x16` | 0.059 ± 0.000 | 0.054 ± 0.000 | 0.086 ± 0.000 | 0.028 ± 0.000 |
| small | `grad_sum_eigh_vjp` | f64 | 1 | `2x2` | 0.037 ± 0.000 | 0.018 ± 0.000 | 0.066 ± 0.001 | 0.008 ± 0.000 |
| small | `grad_sum_eigh_vjp` | f64 | 1 | `32x32` | 0.118 ± 0.000 | 0.153 ± 0.000 | 0.141 ± 0.000 | 0.088 ± 0.000 |
| small | `grad_sum_eigh_vjp` | f64 | 1 | `4x4` | 0.039 ± 0.000 | 0.021 ± 0.000 | 0.068 ± 0.000 | 0.010 ± 0.000 |
| small | `grad_sum_eigh_vjp` | f64 | 1 | `8x8` | 0.043 ± 0.000 | 0.029 ± 0.000 | 0.072 ± 0.001 | 0.012 ± 0.000 |
| small | `grad_sum_lu_jvp` | f64 | 1 | `16x16` | 0.236 ± 0.001 | 0.031 ± 0.000 | 0.138 ± 0.002 | 0.014 ± 0.000 |
| small | `grad_sum_lu_jvp` | f64 | 1 | `2x2` | 0.222 ± 0.001 | 0.024 ± 0.000 | 0.126 ± 0.001 | 0.010 ± 0.000 |
| small | `grad_sum_lu_jvp` | f64 | 1 | `32x32` | 0.260 ± 0.000 | 0.047 ± 0.000 | 0.177 ± 0.003 | 0.025 ± 0.000 |
| small | `grad_sum_lu_jvp` | f64 | 1 | `4x4` | 0.224 ± 0.001 | 0.025 ± 0.000 | 0.125 ± 0.002 | 0.010 ± 0.000 |
| small | `grad_sum_lu_jvp` | f64 | 1 | `8x8` | 0.228 ± 0.001 | 0.027 ± 0.000 | 0.128 ± 0.001 | 0.014 ± 0.000 |
| small | `grad_sum_lu_vjp` | f64 | 1 | `16x16` | 0.102 ± 0.000 | 0.029 ± 0.000 | 0.108 ± 0.001 | 0.013 ± 0.000 |
| small | `grad_sum_lu_vjp` | f64 | 1 | `2x2` | 0.092 ± 0.001 | 0.022 ± 0.000 | 0.098 ± 0.001 | 0.010 ± 0.000 |
| small | `grad_sum_lu_vjp` | f64 | 1 | `32x32` | 0.123 ± 0.001 | 0.046 ± 0.000 | 0.135 ± 0.001 | 0.026 ± 0.000 |
| small | `grad_sum_lu_vjp` | f64 | 1 | `4x4` | 0.093 ± 0.000 | 0.023 ± 0.000 | 0.100 ± 0.001 | 0.010 ± 0.000 |
| small | `grad_sum_lu_vjp` | f64 | 1 | `8x8` | 0.096 ± 0.000 | 0.025 ± 0.000 | 0.102 ± 0.001 | 0.012 ± 0.000 |
| small | `grad_sum_qr_jvp` | f64 | 1 | `16x16` | 0.264 ± 0.001 | 0.046 ± 0.000 | 0.100 ± 0.002 | 0.013 ± 0.000 |
| small | `grad_sum_qr_jvp` | f64 | 1 | `2x2` | 0.244 ± 0.001 | 0.031 ± 0.000 | 0.091 ± 0.001 | 0.009 ± 0.000 |
| small | `grad_sum_qr_jvp` | f64 | 1 | `32x32` | 0.317 ± 0.000 | 0.085 ± 0.000 | 0.128 ± 0.001 | 0.034 ± 0.000 |
| small | `grad_sum_qr_jvp` | f64 | 1 | `4x4` | 0.246 ± 0.001 | 0.031 ± 0.000 | 0.091 ± 0.001 | 0.010 ± 0.000 |
| small | `grad_sum_qr_jvp` | f64 | 1 | `8x8` | 0.250 ± 0.001 | 0.034 ± 0.000 | 0.093 ± 0.002 | 0.012 ± 0.000 |
| small | `grad_sum_qr_vjp` | f64 | 1 | `16x16` | 0.096 ± 0.001 | 0.045 ± 0.000 | 0.102 ± 0.001 | 0.013 ± 0.000 |
| small | `grad_sum_qr_vjp` | f64 | 1 | `2x2` | 0.084 ± 0.000 | 0.030 ± 0.000 | 0.093 ± 0.001 | 0.009 ± 0.000 |
| small | `grad_sum_qr_vjp` | f64 | 1 | `32x32` | 0.128 ± 0.000 | 0.084 ± 0.000 | 0.129 ± 0.001 | 0.033 ± 0.000 |
| small | `grad_sum_qr_vjp` | f64 | 1 | `4x4` | 0.084 ± 0.001 | 0.031 ± 0.000 | 0.093 ± 0.001 | 0.010 ± 0.000 |
| small | `grad_sum_qr_vjp` | f64 | 1 | `8x8` | 0.088 ± 0.001 | 0.034 ± 0.000 | 0.094 ± 0.001 | 0.010 ± 0.000 |
| small | `grad_sum_solve_jvp` | f64 | 1 | `16x16,rhs=1` | 0.074 ± 0.001 | 0.023 ± 0.000 | 0.215 ± 0.001 | 0.012 ± 0.000 |
| small | `grad_sum_solve_jvp` | f64 | 1 | `2x2,rhs=1` | 0.069 ± 0.001 | 0.019 ± 0.000 | 0.207 ± 0.001 | 0.009 ± 0.000 |
| small | `grad_sum_solve_jvp` | f64 | 1 | `32x32,rhs=1` | 0.082 ± 0.001 | 0.029 ± 0.000 | 0.225 ± 0.002 | 0.013 ± 0.000 |
| small | `grad_sum_solve_jvp` | f64 | 1 | `4x4,rhs=1` | 0.069 ± 0.001 | 0.020 ± 0.000 | 0.208 ± 0.001 | 0.009 ± 0.000 |
| small | `grad_sum_solve_jvp` | f64 | 1 | `8x8,rhs=1` | 0.071 ± 0.000 | 0.020 ± 0.000 | 0.211 ± 0.001 | 0.010 ± 0.000 |
| small | `grad_sum_solve_vjp` | f64 | 1 | `16x16,rhs=1` | 0.043 ± 0.000 | 0.022 ± 0.000 | 0.093 ± 0.001 | 0.013 ± 0.000 |
| small | `grad_sum_solve_vjp` | f64 | 1 | `2x2,rhs=1` | 0.041 ± 0.001 | 0.019 ± 0.000 | 0.089 ± 0.001 | 0.010 ± 0.000 |
| small | `grad_sum_solve_vjp` | f64 | 1 | `32x32,rhs=1` | 0.048 ± 0.000 | 0.029 ± 0.000 | 0.105 ± 0.001 | 0.015 ± 0.000 |
| small | `grad_sum_solve_vjp` | f64 | 1 | `4x4,rhs=1` | 0.041 ± 0.001 | 0.019 ± 0.000 | 0.089 ± 0.001 | 0.010 ± 0.000 |
| small | `grad_sum_solve_vjp` | f64 | 1 | `8x8,rhs=1` | 0.041 ± 0.000 | 0.020 ± 0.000 | 0.089 ± 0.000 | 0.011 ± 0.000 |
| small | `grad_sum_svd_s_jvp` | f64 | 1 | `16x16` | 0.143 ± 0.001 | 0.064 ± 0.000 | 0.168 ± 0.004 | 0.044 ± 0.000 |
| small | `grad_sum_svd_s_jvp` | f64 | 1 | `2x2` | 0.070 ± 0.001 | 0.014 ± 0.000 | 0.118 ± 0.001 | 0.009 ± 0.000 |
| small | `grad_sum_svd_s_jvp` | f64 | 1 | `32x32` | 0.337 ± 0.001 | 0.198 ± 0.000 | 0.285 ± 0.003 | 0.133 ± 0.000 |
| small | `grad_sum_svd_s_jvp` | f64 | 1 | `4x4` | 0.075 ± 0.001 | 0.017 ± 0.000 | 0.121 ± 0.002 | 0.011 ± 0.000 |
| small | `grad_sum_svd_s_jvp` | f64 | 1 | `8x8` | 0.089 ± 0.001 | 0.028 ± 0.000 | 0.135 ± 0.001 | 0.015 ± 0.000 |
| small | `grad_sum_svd_s_vjp` | f64 | 1 | `16x16` | 0.072 ± 0.001 | 0.063 ± 0.000 | 0.114 ± 0.001 | 0.045 ± 0.000 |
| small | `grad_sum_svd_s_vjp` | f64 | 1 | `2x2` | 0.035 ± 0.001 | 0.013 ± 0.000 | 0.073 ± 0.001 | 0.010 ± 0.000 |
| small | `grad_sum_svd_s_vjp` | f64 | 1 | `32x32` | 0.170 ± 0.000 | 0.196 ± 0.000 | 0.218 ± 0.004 | 0.134 ± 0.000 |
| small | `grad_sum_svd_s_vjp` | f64 | 1 | `4x4` | 0.038 ± 0.001 | 0.017 ± 0.000 | 0.076 ± 0.001 | 0.012 ± 0.000 |
| small | `grad_sum_svd_s_vjp` | f64 | 1 | `8x8` | 0.045 ± 0.001 | 0.027 ± 0.000 | 0.086 ± 0.001 | 0.015 ± 0.000 |

### Loss Definitions

- `grad_sum_eigh`: loss = sum(eigenvalues); w.r.t. SPD input matrix A
- `grad_sum_lu`: loss = sum(L) + sum(U); w.r.t. input matrix A
- `grad_sum_qr`: loss = sum(Q) + sum(R); w.r.t. input matrix A
- `grad_sum_solve`: loss = sum(solve(A, b)); w.r.t. input matrix A (rhs fixed)
- `grad_sum_svd_s`: loss = sum(singular values); w.r.t. input matrix A

## Threads: 4

Source report: `data/results/evo2-zen5-16c/cpu/einsum/20261212_130501/linalg_jvp_vjp_report.md`.


- Suite: `cpu/linalg_jvp_vjp`
- Target profile: `evo2-zen5-16c`
- Suite file: `benchmarks/cpu/einsum.yaml`
- Run metadata: `data/results/evo2-zen5-16c/cpu/einsum/20261212_130501/run.yaml`
- Timestamp: `2026-12-12T04:05:01.781102+00:00`

Latest run: `./scripts/run_all.sh 4`.

Derived from the CPU ops CSV under `data/results/evo2-zen5-16c/cpu/einsum/20261212_130501`.

- tenferro-rs commit: `d87a554ba64117525dd5c2415b373f8ebd09891c`

### CPU Information

- Model: `AMD RYZEN AI MAX+ 395 w/ Radeon 8060S`
- Vendor: `AuthenticAMD`
- Logical CPUs: `16`
- Sockets: `1`
- Cores per socket: `16`
- Threads per core: `1`
- NUMA nodes: `1`
- Transparent huge pages: `madvise (always [madvise] never)`
- Transparent huge page defrag: `madvise (always defer defer+madvise [madvise] never)`
- Python platform: `Linux-7.0.0-44-generic-x86_64-with-glibc2.39`
- L3 domains (shared CPUs): `0-7; 8-15`
- CPU boost: `disabled`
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

- PyTorch: BLAS provider `mkl`, version `2.12.0+cpu`, BLAS_INFO `mkl`, LAPACK_INFO `mkl`
  - linked BLAS/LAPACK libs: `/home/shinaoka/work/tenferro-evo2-0.12/tenferro-benchmark/.venv/lib/python3.12/site-packages/torch/lib/libgomp.so.1`
- JAX: dot backend `xla_cpu`, version `0.10.1`, jaxlib `0.10.1`, default backend `cpu`, LAPACK provider `none_detected`


- CSV: `data/results/evo2-zen5-16c/cpu/einsum/20261212_130501/cpu_ops_t4_20261212_130501.csv`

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
| large | `grad_sum_eigh_jvp` | f64 | 4 | `1024x1024` | 154.806 ± 0.300 | 123.305 ± 0.929 | 144.432 ± 3.854 | 125.685 ± 2.767 |
| large | `grad_sum_eigh_jvp` | f64 | 4 | `256x256` | 11.342 ± 0.052 | 9.029 ± 0.145 | 4.041 ± 0.026 | 5.128 ± 0.108 |
| large | `grad_sum_eigh_jvp` | f64 | 4 | `512x512` | 27.749 ± 0.021 | 26.292 ± 0.063 | 22.326 ± 0.032 | 26.168 ± 0.180 |
| large | `grad_sum_eigh_vjp` | f64 | 4 | `1024x1024` | 87.581 ± 4.043 | 122.720 ± 0.682 | 102.144 ± 0.980 | 128.815 ± 2.517 |
| large | `grad_sum_eigh_vjp` | f64 | 4 | `256x256` | 5.843 ± 0.016 | 9.176 ± 0.032 | 3.473 ± 0.009 | 5.159 ± 0.016 |
| large | `grad_sum_eigh_vjp` | f64 | 4 | `512x512` | 14.947 ± 0.016 | 26.189 ± 0.030 | 17.881 ± 0.403 | 26.600 ± 0.057 |
| large | `grad_sum_lu_jvp` | f64 | 4 | `1024x1024` | 85.540 ± 3.738 | 43.983 ± 0.072 | 186.948 ± 1.690 | 57.099 ± 1.837 |
| large | `grad_sum_lu_jvp` | f64 | 4 | `256x256` | 2.599 ± 0.019 | 1.611 ± 0.004 | 3.755 ± 0.056 | 1.327 ± 0.026 |
| large | `grad_sum_lu_jvp` | f64 | 4 | `512x512` | 12.842 ± 0.055 | 7.479 ± 0.025 | 29.995 ± 0.184 | 9.344 ± 0.232 |
| large | `grad_sum_lu_vjp` | f64 | 4 | `1024x1024` | 86.022 ± 0.662 | 49.120 ± 0.081 | 85.345 ± 0.953 | 59.276 ± 0.551 |
| large | `grad_sum_lu_vjp` | f64 | 4 | `256x256` | 2.192 ± 0.004 | 1.669 ± 0.012 | 1.812 ± 0.009 | 1.360 ± 0.043 |
| large | `grad_sum_lu_vjp` | f64 | 4 | `512x512` | 11.873 ± 0.048 | 8.199 ± 0.009 | 12.555 ± 0.037 | 9.066 ± 0.143 |
| large | `grad_sum_qr_jvp` | f64 | 4 | `1024x1024` | 132.557 ± 1.476 | 74.324 ± 0.067 | 122.102 ± 1.419 | 99.461 ± 1.809 |
| large | `grad_sum_qr_jvp` | f64 | 4 | `256x256` | 3.532 ± 0.008 | 2.388 ± 0.012 | 2.821 ± 0.007 | 2.687 ± 0.048 |
| large | `grad_sum_qr_jvp` | f64 | 4 | `512x512` | 19.583 ± 0.049 | 12.520 ± 0.013 | 20.048 ± 0.043 | 17.757 ± 0.266 |
| large | `grad_sum_qr_vjp` | f64 | 4 | `1024x1024` | 107.546 ± 0.398 | 72.884 ± 0.112 | 125.195 ± 2.386 | 102.588 ± 1.338 |
| large | `grad_sum_qr_vjp` | f64 | 4 | `256x256` | 2.519 ± 0.009 | 2.366 ± 0.010 | 3.033 ± 0.045 | 2.821 ± 0.028 |
| large | `grad_sum_qr_vjp` | f64 | 4 | `512x512` | 15.434 ± 0.017 | 12.604 ± 0.185 | 22.512 ± 0.111 | 18.617 ± 0.236 |
| large | `grad_sum_solve_jvp` | f64 | 4 | `1024x1024,rhs=1` | 10.567 ± 0.098 | 9.355 ± 0.023 | 9.056 ± 0.036 | 7.717 ± 0.080 |
| large | `grad_sum_solve_jvp` | f64 | 4 | `256x256,rhs=1` | 0.604 ± 0.003 | 0.501 ± 0.003 | 0.515 ± 0.015 | 0.367 ± 0.005 |
| large | `grad_sum_solve_jvp` | f64 | 4 | `512x512,rhs=1` | 2.015 ± 0.042 | 1.867 ± 0.005 | 1.921 ± 0.029 | 1.766 ± 0.044 |
| large | `grad_sum_solve_vjp` | f64 | 4 | `1024x1024,rhs=1` | 5.282 ± 0.087 | 8.990 ± 0.021 | 15.064 ± 0.045 | 7.462 ± 0.033 |
| large | `grad_sum_solve_vjp` | f64 | 4 | `256x256,rhs=1` | 0.339 ± 0.002 | 0.503 ± 0.006 | 0.584 ± 0.015 | 0.387 ± 0.007 |
| large | `grad_sum_solve_vjp` | f64 | 4 | `512x512,rhs=1` | 1.076 ± 0.036 | 1.871 ± 0.006 | 2.880 ± 0.021 | 1.787 ± 0.044 |
| large | `grad_sum_svd_s_jvp` | f64 | 4 | `1024x1024` | 298.613 ± 0.652 | 230.510 ± 1.772 | 339.896 ± 4.576 | 340.207 ± 12.409 |
| large | `grad_sum_svd_s_jvp` | f64 | 4 | `256x256` | 19.147 ± 0.032 | 14.844 ± 0.034 | 10.919 ± 0.051 | 10.269 ± 0.147 |
| large | `grad_sum_svd_s_jvp` | f64 | 4 | `512x512` | 56.250 ± 0.072 | 46.318 ± 0.105 | 64.249 ± 1.641 | 72.659 ± 0.551 |
| large | `grad_sum_svd_s_vjp` | f64 | 4 | `1024x1024` | 160.352 ± 0.288 | 243.994 ± 1.231 | 308.757 ± 11.355 | 338.493 ± 4.036 |
| large | `grad_sum_svd_s_vjp` | f64 | 4 | `256x256` | 9.760 ± 0.027 | 14.902 ± 0.012 | 10.187 ± 0.027 | 10.264 ± 0.126 |
| large | `grad_sum_svd_s_vjp` | f64 | 4 | `512x512` | 28.897 ± 0.046 | 46.207 ± 0.051 | 64.466 ± 0.393 | 74.145 ± 0.692 |
| small | `grad_sum_eigh_jvp` | f64 | 4 | `16x16` | 0.133 ± 0.001 | 0.058 ± 0.000 | 0.102 ± 0.001 | 0.028 ± 0.000 |
| small | `grad_sum_eigh_jvp` | f64 | 4 | `2x2` | 0.092 ± 0.000 | 0.022 ± 0.000 | 0.079 ± 0.001 | 0.008 ± 0.000 |
| small | `grad_sum_eigh_jvp` | f64 | 4 | `32x32` | 0.273 ± 0.003 | 0.163 ± 0.002 | 0.169 ± 0.003 | 0.088 ± 0.001 |
| small | `grad_sum_eigh_jvp` | f64 | 4 | `4x4` | 0.096 ± 0.001 | 0.025 ± 0.000 | 0.081 ± 0.001 | 0.010 ± 0.000 |
| small | `grad_sum_eigh_jvp` | f64 | 4 | `8x8` | 0.105 ± 0.000 | 0.032 ± 0.000 | 0.085 ± 0.001 | 0.011 ± 0.000 |
| small | `grad_sum_eigh_vjp` | f64 | 4 | `16x16` | 0.062 ± 0.000 | 0.057 ± 0.000 | 0.087 ± 0.001 | 0.029 ± 0.000 |
| small | `grad_sum_eigh_vjp` | f64 | 4 | `2x2` | 0.040 ± 0.001 | 0.022 ± 0.000 | 0.067 ± 0.001 | 0.008 ± 0.000 |
| small | `grad_sum_eigh_vjp` | f64 | 4 | `32x32` | 0.134 ± 0.001 | 0.162 ± 0.002 | 0.146 ± 0.000 | 0.089 ± 0.001 |
| small | `grad_sum_eigh_vjp` | f64 | 4 | `4x4` | 0.042 ± 0.000 | 0.024 ± 0.000 | 0.069 ± 0.000 | 0.010 ± 0.000 |
| small | `grad_sum_eigh_vjp` | f64 | 4 | `8x8` | 0.047 ± 0.000 | 0.032 ± 0.000 | 0.073 ± 0.000 | 0.011 ± 0.000 |
| small | `grad_sum_lu_jvp` | f64 | 4 | `16x16` | 0.249 ± 0.001 | 0.035 ± 0.000 | 0.146 ± 0.002 | 0.014 ± 0.000 |
| small | `grad_sum_lu_jvp` | f64 | 4 | `2x2` | 0.235 ± 0.002 | 0.029 ± 0.000 | 0.132 ± 0.002 | 0.010 ± 0.000 |
| small | `grad_sum_lu_jvp` | f64 | 4 | `32x32` | 0.316 ± 0.008 | 0.061 ± 0.000 | 0.183 ± 0.003 | 0.023 ± 0.000 |
| small | `grad_sum_lu_jvp` | f64 | 4 | `4x4` | 0.237 ± 0.002 | 0.029 ± 0.000 | 0.132 ± 0.001 | 0.010 ± 0.000 |
| small | `grad_sum_lu_jvp` | f64 | 4 | `8x8` | 0.242 ± 0.001 | 0.031 ± 0.000 | 0.134 ± 0.001 | 0.015 ± 0.000 |
| small | `grad_sum_lu_vjp` | f64 | 4 | `16x16` | 0.113 ± 0.000 | 0.033 ± 0.000 | 0.116 ± 0.001 | 0.013 ± 0.000 |
| small | `grad_sum_lu_vjp` | f64 | 4 | `2x2` | 0.104 ± 0.001 | 0.026 ± 0.000 | 0.106 ± 0.001 | 0.009 ± 0.000 |
| small | `grad_sum_lu_vjp` | f64 | 4 | `32x32` | 0.166 ± 0.004 | 0.059 ± 0.000 | 0.139 ± 0.001 | 0.023 ± 0.000 |
| small | `grad_sum_lu_vjp` | f64 | 4 | `4x4` | 0.105 ± 0.000 | 0.026 ± 0.000 | 0.107 ± 0.001 | 0.010 ± 0.000 |
| small | `grad_sum_lu_vjp` | f64 | 4 | `8x8` | 0.109 ± 0.001 | 0.029 ± 0.000 | 0.108 ± 0.001 | 0.014 ± 0.000 |
| small | `grad_sum_qr_jvp` | f64 | 4 | `16x16` | 0.280 ± 0.001 | 0.051 ± 0.000 | 0.105 ± 0.001 | 0.013 ± 0.000 |
| small | `grad_sum_qr_jvp` | f64 | 4 | `2x2` | 0.259 ± 0.001 | 0.036 ± 0.000 | 0.094 ± 0.002 | 0.009 ± 0.000 |
| small | `grad_sum_qr_jvp` | f64 | 4 | `32x32` | 0.376 ± 0.005 | 0.102 ± 0.001 | 0.133 ± 0.001 | 0.035 ± 0.005 |
| small | `grad_sum_qr_jvp` | f64 | 4 | `4x4` | 0.260 ± 0.001 | 0.037 ± 0.000 | 0.094 ± 0.001 | 0.010 ± 0.000 |
| small | `grad_sum_qr_jvp` | f64 | 4 | `8x8` | 0.265 ± 0.002 | 0.040 ± 0.000 | 0.096 ± 0.001 | 0.014 ± 0.000 |
| small | `grad_sum_qr_vjp` | f64 | 4 | `16x16` | 0.107 ± 0.001 | 0.050 ± 0.000 | 0.107 ± 0.001 | 0.012 ± 0.000 |
| small | `grad_sum_qr_vjp` | f64 | 4 | `2x2` | 0.094 ± 0.001 | 0.035 ± 0.000 | 0.097 ± 0.001 | 0.009 ± 0.000 |
| small | `grad_sum_qr_vjp` | f64 | 4 | `32x32` | 0.175 ± 0.002 | 0.100 ± 0.001 | 0.134 ± 0.001 | 0.034 ± 0.000 |
| small | `grad_sum_qr_vjp` | f64 | 4 | `4x4` | 0.095 ± 0.001 | 0.036 ± 0.000 | 0.098 ± 0.001 | 0.010 ± 0.000 |
| small | `grad_sum_qr_vjp` | f64 | 4 | `8x8` | 0.098 ± 0.001 | 0.039 ± 0.000 | 0.099 ± 0.001 | 0.012 ± 0.000 |
| small | `grad_sum_solve_jvp` | f64 | 4 | `16x16,rhs=1` | 0.079 ± 0.000 | 0.026 ± 0.000 | 0.218 ± 0.001 | 0.012 ± 0.000 |
| small | `grad_sum_solve_jvp` | f64 | 4 | `2x2,rhs=1` | 0.074 ± 0.000 | 0.022 ± 0.000 | 0.211 ± 0.001 | 0.009 ± 0.000 |
| small | `grad_sum_solve_jvp` | f64 | 4 | `32x32,rhs=1` | 0.088 ± 0.002 | 0.032 ± 0.000 | 0.230 ± 0.001 | 0.012 ± 0.000 |
| small | `grad_sum_solve_jvp` | f64 | 4 | `4x4,rhs=1` | 0.074 ± 0.001 | 0.023 ± 0.000 | 0.211 ± 0.001 | 0.009 ± 0.000 |
| small | `grad_sum_solve_jvp` | f64 | 4 | `8x8,rhs=1` | 0.077 ± 0.000 | 0.023 ± 0.000 | 0.212 ± 0.002 | 0.010 ± 0.000 |
| small | `grad_sum_solve_vjp` | f64 | 4 | `16x16,rhs=1` | 0.047 ± 0.001 | 0.026 ± 0.000 | 0.096 ± 0.001 | 0.013 ± 0.000 |
| small | `grad_sum_solve_vjp` | f64 | 4 | `2x2,rhs=1` | 0.044 ± 0.001 | 0.022 ± 0.000 | 0.091 ± 0.001 | 0.010 ± 0.000 |
| small | `grad_sum_solve_vjp` | f64 | 4 | `32x32,rhs=1` | 0.052 ± 0.001 | 0.033 ± 0.000 | 0.108 ± 0.001 | 0.014 ± 0.000 |
| small | `grad_sum_solve_vjp` | f64 | 4 | `4x4,rhs=1` | 0.045 ± 0.001 | 0.022 ± 0.000 | 0.090 ± 0.000 | 0.010 ± 0.000 |
| small | `grad_sum_solve_vjp` | f64 | 4 | `8x8,rhs=1` | 0.045 ± 0.001 | 0.023 ± 0.000 | 0.091 ± 0.000 | 0.011 ± 0.000 |
| small | `grad_sum_svd_s_jvp` | f64 | 4 | `16x16` | 0.148 ± 0.000 | 0.066 ± 0.000 | 0.169 ± 0.004 | 0.046 ± 0.000 |
| small | `grad_sum_svd_s_jvp` | f64 | 4 | `2x2` | 0.074 ± 0.001 | 0.016 ± 0.000 | 0.119 ± 0.002 | 0.009 ± 0.000 |
| small | `grad_sum_svd_s_jvp` | f64 | 4 | `32x32` | 0.361 ± 0.008 | 0.210 ± 0.001 | 0.293 ± 0.003 | 0.135 ± 0.001 |
| small | `grad_sum_svd_s_jvp` | f64 | 4 | `4x4` | 0.079 ± 0.001 | 0.019 ± 0.000 | 0.123 ± 0.001 | 0.012 ± 0.000 |
| small | `grad_sum_svd_s_jvp` | f64 | 4 | `8x8` | 0.094 ± 0.001 | 0.030 ± 0.000 | 0.135 ± 0.002 | 0.015 ± 0.000 |
| small | `grad_sum_svd_s_vjp` | f64 | 4 | `16x16` | 0.075 ± 0.001 | 0.065 ± 0.000 | 0.117 ± 0.001 | 0.046 ± 0.000 |
| small | `grad_sum_svd_s_vjp` | f64 | 4 | `2x2` | 0.038 ± 0.001 | 0.015 ± 0.000 | 0.075 ± 0.001 | 0.009 ± 0.000 |
| small | `grad_sum_svd_s_vjp` | f64 | 4 | `32x32` | 0.186 ± 0.001 | 0.209 ± 0.002 | 0.226 ± 0.005 | 0.135 ± 0.001 |
| small | `grad_sum_svd_s_vjp` | f64 | 4 | `4x4` | 0.041 ± 0.001 | 0.018 ± 0.000 | 0.078 ± 0.000 | 0.012 ± 0.000 |
| small | `grad_sum_svd_s_vjp` | f64 | 4 | `8x8` | 0.048 ± 0.001 | 0.029 ± 0.000 | 0.089 ± 0.001 | 0.015 ± 0.000 |

### Loss Definitions

- `grad_sum_eigh`: loss = sum(eigenvalues); w.r.t. SPD input matrix A
- `grad_sum_lu`: loss = sum(L) + sum(U); w.r.t. input matrix A
- `grad_sum_qr`: loss = sum(Q) + sum(R); w.r.t. input matrix A
- `grad_sum_solve`: loss = sum(solve(A, b)); w.r.t. input matrix A (rhs fixed)
- `grad_sum_svd_s`: loss = sum(singular values); w.r.t. input matrix A

## Threads: 8

Source report: `data/results/evo2-zen5-16c/cpu/einsum/20261212_133536/linalg_jvp_vjp_report.md`.


- Suite: `cpu/linalg_jvp_vjp`
- Target profile: `evo2-zen5-16c`
- Suite file: `benchmarks/cpu/einsum.yaml`
- Run metadata: `data/results/evo2-zen5-16c/cpu/einsum/20261212_133536/run.yaml`
- Timestamp: `2026-12-12T04:35:36.239209+00:00`

Latest run: `./scripts/run_all.sh 8`.

Derived from the CPU ops CSV under `data/results/evo2-zen5-16c/cpu/einsum/20261212_133536`.

- tenferro-rs commit: `d87a554ba64117525dd5c2415b373f8ebd09891c`

### CPU Information

- Model: `AMD RYZEN AI MAX+ 395 w/ Radeon 8060S`
- Vendor: `AuthenticAMD`
- Logical CPUs: `16`
- Sockets: `1`
- Cores per socket: `16`
- Threads per core: `1`
- NUMA nodes: `1`
- Transparent huge pages: `madvise (always [madvise] never)`
- Transparent huge page defrag: `madvise (always defer defer+madvise [madvise] never)`
- Python platform: `Linux-7.0.0-44-generic-x86_64-with-glibc2.39`
- L3 domains (shared CPUs): `0-7; 8-15`
- CPU boost: `disabled`
- Container: `none`

### Thread Environment

- OMP_NUM_THREADS: `8`
- OMP_THREAD_LIMIT: `8`
- OMP_DYNAMIC: `FALSE`
- RAYON_NUM_THREADS: `8`
- OPENBLAS_NUM_THREADS: `8`
- GOTO_NUM_THREADS: `8`
- MKL_NUM_THREADS: `8`
- VECLIB_MAXIMUM_THREADS: `8`
- VECLIB_NUM_THREADS: `8`
- NUMEXPR_NUM_THREADS: `8`
- BLIS_NUM_THREADS: `8`
- XLA_FLAGS: `--xla_cpu_multi_thread_eigen=true --xla_cpu_experimental_ynn_fusion_type= intra_op_parallelism_threads=8`

### Tenferro CPU BLAS Backend

- tenferro-rs features: `native`

### Python Backend Providers

- PyTorch: BLAS provider `mkl`, version `2.12.0+cpu`, BLAS_INFO `mkl`, LAPACK_INFO `mkl`
  - linked BLAS/LAPACK libs: `/home/shinaoka/work/tenferro-evo2-0.12/tenferro-benchmark/.venv/lib/python3.12/site-packages/torch/lib/libgomp.so.1`
- JAX: dot backend `xla_cpu`, version `0.10.1`, jaxlib `0.10.1`, default backend `cpu`, LAPACK provider `none_detected`


- CSV: `data/results/evo2-zen5-16c/cpu/einsum/20261212_133536/cpu_ops_t8_20261212_133536.csv`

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
| large | `grad_sum_eigh_jvp` | f64 | 8 | `1024x1024` | 102.212 ± 0.337 | 93.640 ± 0.378 | 89.991 ± 1.803 | 107.841 ± 5.115 |
| large | `grad_sum_eigh_jvp` | f64 | 8 | `256x256` | 10.929 ± 0.013 | 8.970 ± 0.092 | 3.171 ± 0.060 | 5.651 ± 0.135 |
| large | `grad_sum_eigh_jvp` | f64 | 8 | `512x512` | 21.782 ± 0.022 | 22.846 ± 0.015 | 14.144 ± 0.847 | 25.526 ± 2.061 |
| large | `grad_sum_eigh_vjp` | f64 | 8 | `1024x1024` | 57.687 ± 3.675 | 92.822 ± 0.415 | 64.096 ± 0.387 | 109.093 ± 4.762 |
| large | `grad_sum_eigh_vjp` | f64 | 8 | `256x256` | 5.616 ± 0.026 | 9.012 ± 0.065 | 2.865 ± 0.014 | 5.754 ± 0.378 |
| large | `grad_sum_eigh_vjp` | f64 | 8 | `512x512` | 11.462 ± 0.089 | 22.824 ± 0.041 | 11.058 ± 0.041 | 26.297 ± 1.764 |
| large | `grad_sum_lu_jvp` | f64 | 8 | `1024x1024` | 52.361 ± 2.426 | 29.094 ± 0.055 | 112.915 ± 0.844 | 43.060 ± 3.720 |
| large | `grad_sum_lu_jvp` | f64 | 8 | `256x256` | 2.224 ± 0.008 | 1.437 ± 0.003 | 2.493 ± 0.024 | 1.293 ± 0.090 |
| large | `grad_sum_lu_jvp` | f64 | 8 | `512x512` | 9.116 ± 0.142 | 5.670 ± 0.008 | 19.258 ± 0.244 | 6.760 ± 0.616 |
| large | `grad_sum_lu_vjp` | f64 | 8 | `1024x1024` | 51.222 ± 0.755 | 32.533 ± 0.086 | 51.855 ± 0.667 | 41.056 ± 2.692 |
| large | `grad_sum_lu_vjp` | f64 | 8 | `256x256` | 1.787 ± 0.002 | 1.499 ± 0.007 | 1.269 ± 0.010 | 1.430 ± 0.048 |
| large | `grad_sum_lu_vjp` | f64 | 8 | `512x512` | 8.145 ± 0.069 | 6.231 ± 0.022 | 8.025 ± 0.022 | 7.388 ± 0.184 |
| large | `grad_sum_qr_jvp` | f64 | 8 | `1024x1024` | 78.458 ± 0.687 | 48.273 ± 0.361 | 77.930 ± 0.710 | 84.457 ± 5.294 |
| large | `grad_sum_qr_jvp` | f64 | 8 | `256x256` | 2.929 ± 0.011 | 2.094 ± 0.007 | 2.179 ± 0.010 | 2.986 ± 0.364 |
| large | `grad_sum_qr_jvp` | f64 | 8 | `512x512` | 13.543 ± 0.050 | 9.372 ± 0.067 | 13.195 ± 0.094 | 16.503 ± 1.843 |
| large | `grad_sum_qr_vjp` | f64 | 8 | `1024x1024` | 66.437 ± 0.507 | 46.939 ± 0.251 | 78.662 ± 1.002 | 86.833 ± 6.753 |
| large | `grad_sum_qr_vjp` | f64 | 8 | `256x256` | 2.020 ± 0.008 | 2.106 ± 0.005 | 2.299 ± 0.014 | 3.304 ± 0.308 |
| large | `grad_sum_qr_vjp` | f64 | 8 | `512x512` | 10.519 ± 0.032 | 9.062 ± 0.130 | 14.518 ± 0.105 | 17.483 ± 0.801 |
| large | `grad_sum_solve_jvp` | f64 | 8 | `1024x1024,rhs=1` | 8.111 ± 0.028 | 7.024 ± 0.027 | 5.524 ± 1.215 | 6.490 ± 0.220 |
| large | `grad_sum_solve_jvp` | f64 | 8 | `256x256,rhs=1` | 0.569 ± 0.005 | 0.477 ± 0.003 | 0.531 ± 0.018 | 0.586 ± 0.033 |
| large | `grad_sum_solve_jvp` | f64 | 8 | `512x512,rhs=1` | 1.700 ± 0.014 | 1.622 ± 0.010 | 1.341 ± 0.031 | 2.197 ± 0.111 |
| large | `grad_sum_solve_vjp` | f64 | 8 | `1024x1024,rhs=1` | 3.944 ± 0.077 | 6.656 ± 0.018 | 10.326 ± 0.101 | 6.637 ± 0.984 |
| large | `grad_sum_solve_vjp` | f64 | 8 | `256x256,rhs=1` | 0.325 ± 0.003 | 0.482 ± 0.003 | 0.596 ± 0.015 | 0.578 ± 0.079 |
| large | `grad_sum_solve_vjp` | f64 | 8 | `512x512,rhs=1` | 0.924 ± 0.014 | 1.651 ± 0.006 | 1.948 ± 0.019 | 2.026 ± 0.020 |
| large | `grad_sum_svd_s_jvp` | f64 | 8 | `1024x1024` | 232.390 ± 0.359 | 183.946 ± 1.832 | 241.151 ± 5.550 | 317.319 ± 6.666 |
| large | `grad_sum_svd_s_jvp` | f64 | 8 | `256x256` | 18.932 ± 0.051 | 14.647 ± 0.077 | 12.093 ± 2.193 | 10.610 ± 0.871 |
| large | `grad_sum_svd_s_jvp` | f64 | 8 | `512x512` | 49.275 ± 0.097 | 41.599 ± 0.167 | 47.825 ± 0.074 | 76.657 ± 1.232 |
| large | `grad_sum_svd_s_vjp` | f64 | 8 | `1024x1024` | 123.995 ± 0.208 | 195.442 ± 1.243 | 229.972 ± 4.370 | 326.441 ± 8.764 |
| large | `grad_sum_svd_s_vjp` | f64 | 8 | `256x256` | 9.578 ± 0.020 | 14.691 ± 0.017 | 9.279 ± 0.026 | 10.702 ± 0.305 |
| large | `grad_sum_svd_s_vjp` | f64 | 8 | `512x512` | 25.062 ± 0.065 | 41.430 ± 0.040 | 48.717 ± 1.216 | 75.979 ± 1.366 |
| small | `grad_sum_eigh_jvp` | f64 | 8 | `16x16` | 0.134 ± 0.000 | 0.059 ± 0.000 | 0.104 ± 0.002 | 0.028 ± 0.000 |
| small | `grad_sum_eigh_jvp` | f64 | 8 | `2x2` | 0.091 ± 0.001 | 0.023 ± 0.000 | 0.081 ± 0.002 | 0.008 ± 0.000 |
| small | `grad_sum_eigh_jvp` | f64 | 8 | `32x32` | 0.266 ± 0.002 | 0.164 ± 0.003 | 0.172 ± 0.004 | 0.091 ± 0.002 |
| small | `grad_sum_eigh_jvp` | f64 | 8 | `4x4` | 0.095 ± 0.001 | 0.026 ± 0.000 | 0.082 ± 0.002 | 0.010 ± 0.000 |
| small | `grad_sum_eigh_jvp` | f64 | 8 | `8x8` | 0.105 ± 0.000 | 0.033 ± 0.000 | 0.087 ± 0.002 | 0.011 ± 0.000 |
| small | `grad_sum_eigh_vjp` | f64 | 8 | `16x16` | 0.063 ± 0.000 | 0.058 ± 0.000 | 0.088 ± 0.001 | 0.029 ± 0.000 |
| small | `grad_sum_eigh_vjp` | f64 | 8 | `2x2` | 0.042 ± 0.001 | 0.022 ± 0.000 | 0.068 ± 0.001 | 0.008 ± 0.000 |
| small | `grad_sum_eigh_vjp` | f64 | 8 | `32x32` | 0.132 ± 0.001 | 0.162 ± 0.002 | 0.148 ± 0.001 | 0.089 ± 0.000 |
| small | `grad_sum_eigh_vjp` | f64 | 8 | `4x4` | 0.043 ± 0.000 | 0.025 ± 0.000 | 0.070 ± 0.000 | 0.010 ± 0.000 |
| small | `grad_sum_eigh_vjp` | f64 | 8 | `8x8` | 0.048 ± 0.000 | 0.033 ± 0.000 | 0.074 ± 0.001 | 0.011 ± 0.000 |
| small | `grad_sum_lu_jvp` | f64 | 8 | `16x16` | 0.251 ± 0.001 | 0.036 ± 0.000 | 0.148 ± 0.002 | 0.014 ± 0.000 |
| small | `grad_sum_lu_jvp` | f64 | 8 | `2x2` | 0.238 ± 0.001 | 0.030 ± 0.000 | 0.137 ± 0.002 | 0.009 ± 0.000 |
| small | `grad_sum_lu_jvp` | f64 | 8 | `32x32` | 0.310 ± 0.007 | 0.061 ± 0.000 | 0.226 ± 0.003 | 0.034 ± 0.001 |
| small | `grad_sum_lu_jvp` | f64 | 8 | `4x4` | 0.240 ± 0.001 | 0.030 ± 0.000 | 0.136 ± 0.001 | 0.010 ± 0.000 |
| small | `grad_sum_lu_jvp` | f64 | 8 | `8x8` | 0.244 ± 0.001 | 0.032 ± 0.000 | 0.138 ± 0.002 | 0.015 ± 0.000 |
| small | `grad_sum_lu_vjp` | f64 | 8 | `16x16` | 0.115 ± 0.000 | 0.034 ± 0.000 | 0.115 ± 0.001 | 0.013 ± 0.000 |
| small | `grad_sum_lu_vjp` | f64 | 8 | `2x2` | 0.106 ± 0.001 | 0.027 ± 0.000 | 0.107 ± 0.001 | 0.009 ± 0.000 |
| small | `grad_sum_lu_vjp` | f64 | 8 | `32x32` | 0.167 ± 0.002 | 0.061 ± 0.000 | 0.147 ± 0.001 | 0.036 ± 0.001 |
| small | `grad_sum_lu_vjp` | f64 | 8 | `4x4` | 0.106 ± 0.000 | 0.027 ± 0.000 | 0.108 ± 0.001 | 0.010 ± 0.000 |
| small | `grad_sum_lu_vjp` | f64 | 8 | `8x8` | 0.110 ± 0.000 | 0.029 ± 0.000 | 0.109 ± 0.001 | 0.014 ± 0.000 |
| small | `grad_sum_qr_jvp` | f64 | 8 | `16x16` | 0.279 ± 0.001 | 0.052 ± 0.000 | 0.107 ± 0.002 | 0.013 ± 0.000 |
| small | `grad_sum_qr_jvp` | f64 | 8 | `2x2` | 0.259 ± 0.001 | 0.037 ± 0.000 | 0.096 ± 0.001 | 0.009 ± 0.000 |
| small | `grad_sum_qr_jvp` | f64 | 8 | `32x32` | 0.380 ± 0.007 | 0.102 ± 0.001 | 0.141 ± 0.001 | 0.045 ± 0.108 |
| small | `grad_sum_qr_jvp` | f64 | 8 | `4x4` | 0.261 ± 0.000 | 0.038 ± 0.000 | 0.096 ± 0.001 | 0.011 ± 0.000 |
| small | `grad_sum_qr_jvp` | f64 | 8 | `8x8` | 0.265 ± 0.001 | 0.041 ± 0.000 | 0.098 ± 0.002 | 0.014 ± 0.000 |
| small | `grad_sum_qr_vjp` | f64 | 8 | `16x16` | 0.107 ± 0.001 | 0.051 ± 0.000 | 0.109 ± 0.001 | 0.012 ± 0.000 |
| small | `grad_sum_qr_vjp` | f64 | 8 | `2x2` | 0.095 ± 0.001 | 0.036 ± 0.000 | 0.097 ± 0.001 | 0.009 ± 0.000 |
| small | `grad_sum_qr_vjp` | f64 | 8 | `32x32` | 0.174 ± 0.004 | 0.101 ± 0.001 | 0.156 ± 0.001 | 0.046 ± 0.001 |
| small | `grad_sum_qr_vjp` | f64 | 8 | `4x4` | 0.096 ± 0.001 | 0.037 ± 0.000 | 0.100 ± 0.001 | 0.010 ± 0.000 |
| small | `grad_sum_qr_vjp` | f64 | 8 | `8x8` | 0.100 ± 0.001 | 0.040 ± 0.000 | 0.102 ± 0.001 | 0.012 ± 0.000 |
| small | `grad_sum_solve_jvp` | f64 | 8 | `16x16,rhs=1` | 0.080 ± 0.001 | 0.027 ± 0.000 | 0.219 ± 0.001 | 0.012 ± 0.000 |
| small | `grad_sum_solve_jvp` | f64 | 8 | `2x2,rhs=1` | 0.074 ± 0.000 | 0.022 ± 0.000 | 0.213 ± 0.001 | 0.009 ± 0.000 |
| small | `grad_sum_solve_jvp` | f64 | 8 | `32x32,rhs=1` | 0.088 ± 0.001 | 0.033 ± 0.000 | 0.229 ± 0.001 | 0.013 ± 0.000 |
| small | `grad_sum_solve_jvp` | f64 | 8 | `4x4,rhs=1` | 0.075 ± 0.001 | 0.023 ± 0.000 | 0.213 ± 0.001 | 0.009 ± 0.000 |
| small | `grad_sum_solve_jvp` | f64 | 8 | `8x8,rhs=1` | 0.076 ± 0.001 | 0.024 ± 0.000 | 0.214 ± 0.001 | 0.010 ± 0.000 |
| small | `grad_sum_solve_vjp` | f64 | 8 | `16x16,rhs=1` | 0.046 ± 0.001 | 0.026 ± 0.000 | 0.094 ± 0.001 | 0.014 ± 0.000 |
| small | `grad_sum_solve_vjp` | f64 | 8 | `2x2,rhs=1` | 0.044 ± 0.000 | 0.023 ± 0.000 | 0.091 ± 0.001 | 0.010 ± 0.000 |
| small | `grad_sum_solve_vjp` | f64 | 8 | `32x32,rhs=1` | 0.051 ± 0.001 | 0.033 ± 0.000 | 0.107 ± 0.001 | 0.014 ± 0.000 |
| small | `grad_sum_solve_vjp` | f64 | 8 | `4x4,rhs=1` | 0.044 ± 0.000 | 0.023 ± 0.000 | 0.092 ± 0.001 | 0.010 ± 0.000 |
| small | `grad_sum_solve_vjp` | f64 | 8 | `8x8,rhs=1` | 0.045 ± 0.000 | 0.024 ± 0.000 | 0.092 ± 0.000 | 0.011 ± 0.000 |
| small | `grad_sum_svd_s_jvp` | f64 | 8 | `16x16` | 0.147 ± 0.001 | 0.067 ± 0.000 | 0.172 ± 0.004 | 0.046 ± 0.000 |
| small | `grad_sum_svd_s_jvp` | f64 | 8 | `2x2` | 0.073 ± 0.001 | 0.016 ± 0.000 | 0.120 ± 0.001 | 0.009 ± 0.000 |
| small | `grad_sum_svd_s_jvp` | f64 | 8 | `32x32` | 0.362 ± 0.007 | 0.210 ± 0.001 | 0.295 ± 0.003 | 0.135 ± 0.001 |
| small | `grad_sum_svd_s_jvp` | f64 | 8 | `4x4` | 0.079 ± 0.000 | 0.020 ± 0.000 | 0.123 ± 0.001 | 0.012 ± 0.000 |
| small | `grad_sum_svd_s_jvp` | f64 | 8 | `8x8` | 0.092 ± 0.001 | 0.030 ± 0.000 | 0.137 ± 0.001 | 0.015 ± 0.000 |
| small | `grad_sum_svd_s_vjp` | f64 | 8 | `16x16` | 0.076 ± 0.001 | 0.066 ± 0.000 | 0.116 ± 0.001 | 0.046 ± 0.000 |
| small | `grad_sum_svd_s_vjp` | f64 | 8 | `2x2` | 0.039 ± 0.001 | 0.015 ± 0.000 | 0.075 ± 0.001 | 0.009 ± 0.000 |
| small | `grad_sum_svd_s_vjp` | f64 | 8 | `32x32` | 0.187 ± 0.002 | 0.210 ± 0.004 | 0.228 ± 0.003 | 0.135 ± 0.001 |
| small | `grad_sum_svd_s_vjp` | f64 | 8 | `4x4` | 0.041 ± 0.001 | 0.019 ± 0.000 | 0.077 ± 0.001 | 0.012 ± 0.000 |
| small | `grad_sum_svd_s_vjp` | f64 | 8 | `8x8` | 0.049 ± 0.001 | 0.029 ± 0.000 | 0.088 ± 0.001 | 0.015 ± 0.000 |

### Loss Definitions

- `grad_sum_eigh`: loss = sum(eigenvalues); w.r.t. SPD input matrix A
- `grad_sum_lu`: loss = sum(L) + sum(U); w.r.t. input matrix A
- `grad_sum_qr`: loss = sum(Q) + sum(R); w.r.t. input matrix A
- `grad_sum_solve`: loss = sum(solve(A, b)); w.r.t. input matrix A (rhs fixed)
- `grad_sum_svd_s`: loss = sum(singular values); w.r.t. input matrix A
