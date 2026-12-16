# CPU Benchmark Results

- Target profile: `amd-cpu`
- tenferro-rs commit: `6ce8cc43bf5d78624d900c767fea7bc15be56bca`
- Benchmark commit: `d79c736657d53d562bbec2a04b2aef6ea6c3f845`

Generated from the explicit runs below; each section retains its own provenance and thread settings.

## Threads: 1

Source report: `data/results/amd-cpu/cpu/einsum/20261216_175144/cpu_ops_report.md`.


- Suite: `cpu/cpu_ops`
- Target profile: `amd-cpu`
- Suite file: `benchmarks/cpu/einsum.yaml`
- Run metadata: `data/results/amd-cpu/cpu/einsum/20261216_175144/run.yaml`
- Timestamp: `2026-12-16T17:51:44.683559+00:00`

Latest run: `./scripts/run_all.sh 1`.

This file is generated from one CPU ops run under `data/results/amd-cpu/cpu/einsum/20261216_175144`.

- tenferro-rs commit: `6ce8cc43bf5d78624d900c767fea7bc15be56bca`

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


- CSV: `data/results/amd-cpu/cpu/einsum/20261216_175144/cpu_ops_t1_20261216_175144.csv`

### CPU Benchmark Items

Small rows use time/memory-bounded batches, normalized per operation. Tenferro eager/trace share a CPU execution scope outside timing. Eager primal and backward rows reuse a borrowed session entered before sampling. A backward row times the forward pass plus `EagerTensor::backward` run through that session's engine, one operation per sample; its gradients are checked against scalar references before timing, and accumulated gradients are cleared after every sample, outside timing. Raw JSONL records contain batch durations and operation counts.

Median ± IQR (ms). Missing backends are shown as `-`.

| suite | benchmark | dtype | threads | shape | tenferro-rs direct API (ms) | tenferro-rs eager mode (ms) | tenferro-rs trace mode (ms) | PyTorch Python (ms) | JAX Python (XLA CPU) (ms) | Julia (Base/LinearAlgebra) (ms) | Julia (Strided.jl) (ms) |
|---|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|
| batched | `batched_eigh` | f64 | 1 | `2x2xbatch16 (native batch layout)` | - | 0.007 ± 0.000 | 0.007 ± 0.000 | 0.009 ± 0.000 | 0.010 ± 0.001 | - | - |
| batched | `batched_eigh` | f64 | 1 | `2x2xbatch64 (native batch layout)` | - | 0.021 ± 0.000 | 0.020 ± 0.000 | 0.020 ± 0.001 | 0.026 ± 0.000 | - | - |
| batched | `batched_eigh` | f64 | 1 | `4x4xbatch16 (native batch layout)` | - | 0.022 ± 0.000 | 0.022 ± 0.000 | 0.025 ± 0.001 | 0.026 ± 0.001 | - | - |
| batched | `batched_eigh` | f64 | 1 | `4x4xbatch64 (native batch layout)` | - | 0.081 ± 0.000 | 0.081 ± 0.000 | 0.082 ± 0.001 | 0.087 ± 0.002 | - | - |
| batched | `batched_matmul_ikb_kjb_ijb` | f64 | 1 | `2x2xbatch16 (native batch layout)` | - | 0.001 ± 0.000 | 0.002 ± 0.000 | 0.007 ± 0.000 | 0.067 ± 0.001 | - | - |
| batched | `batched_matmul_ikb_kjb_ijb` | f64 | 1 | `2x2xbatch64 (native batch layout)` | - | 0.001 ± 0.000 | 0.002 ± 0.000 | 0.009 ± 0.001 | 0.084 ± 0.003 | - | - |
| batched | `batched_matmul_ikb_kjb_ijb` | f64 | 1 | `4x4xbatch1024 (native batch layout)` | - | 0.014 ± 0.000 | 0.014 ± 0.000 | 0.083 ± 0.001 | 0.091 ± 0.003 | - | - |
| batched | `batched_matmul_ikb_kjb_ijb` | f64 | 1 | `4x4xbatch16 (native batch layout)` | - | 0.002 ± 0.000 | 0.002 ± 0.000 | 0.009 ± 0.000 | 0.085 ± 0.001 | - | - |
| batched | `batched_matmul_ikb_kjb_ijb` | f64 | 1 | `4x4xbatch64 (native batch layout)` | - | 0.002 ± 0.000 | 0.003 ± 0.000 | 0.013 ± 0.000 | 0.087 ± 0.005 | - | - |
| batched | `batched_qr` | f64 | 1 | `2x2xbatch16 (native batch layout)` | - | 0.005 ± 0.000 | 0.004 ± 0.000 | 0.005 ± 0.000 | 0.010 ± 0.001 | - | - |
| batched | `batched_qr` | f64 | 1 | `2x2xbatch64 (native batch layout)` | - | 0.013 ± 0.000 | 0.012 ± 0.000 | 0.010 ± 0.001 | 0.017 ± 0.001 | - | - |
| batched | `batched_qr` | f64 | 1 | `4x4xbatch16 (native batch layout)` | - | 0.009 ± 0.000 | 0.009 ± 0.000 | 0.009 ± 0.001 | 0.015 ± 0.001 | - | - |
| batched | `batched_qr` | f64 | 1 | `4x4xbatch64 (native batch layout)` | - | 0.027 ± 0.000 | 0.026 ± 0.000 | 0.025 ± 0.000 | 0.041 ± 0.000 | - | - |
| batched | `batched_solve` | f64 | 1 | `2x2xbatch16 (native batch layout),rhs=1` | - | 0.005 ± 0.000 | 0.004 ± 0.000 | 0.010 ± 0.001 | 0.010 ± 0.000 | - | - |
| batched | `batched_solve` | f64 | 1 | `2x2xbatch64 (native batch layout),rhs=1` | - | 0.010 ± 0.000 | 0.007 ± 0.000 | 0.013 ± 0.001 | 0.015 ± 0.000 | - | - |
| batched | `batched_solve` | f64 | 1 | `4x4xbatch16 (native batch layout),rhs=1` | - | 0.006 ± 0.000 | 0.005 ± 0.000 | 0.012 ± 0.000 | 0.012 ± 0.001 | - | - |
| batched | `batched_solve` | f64 | 1 | `4x4xbatch64 (native batch layout),rhs=1` | - | 0.013 ± 0.000 | 0.011 ± 0.000 | 0.015 ± 0.000 | 0.020 ± 0.000 | - | - |
| batched | `batched_svd` | f64 | 1 | `2x2xbatch16 (native batch layout)` | - | 0.013 ± 0.000 | 0.012 ± 0.000 | 0.015 ± 0.000 | 0.020 ± 0.001 | - | - |
| batched | `batched_svd` | f64 | 1 | `2x2xbatch64 (native batch layout)` | - | 0.040 ± 0.001 | 0.040 ± 0.000 | 0.046 ± 0.000 | 0.056 ± 0.001 | - | - |
| batched | `batched_svd` | f64 | 1 | `4x4xbatch16 (native batch layout)` | - | 0.035 ± 0.001 | 0.034 ± 0.010 | 0.042 ± 0.000 | 0.046 ± 0.001 | - | - |
| batched | `batched_svd` | f64 | 1 | `4x4xbatch64 (native batch layout)` | - | 0.129 ± 0.000 | 0.131 ± 0.001 | 0.161 ± 0.001 | 0.156 ± 0.002 | - | - |
| batched | `grad_sum_batched_matmul_backward` | f64 | 1 | `2x2xbatch16 (native batch layout)` | - | 0.013 ± 0.001 | 0.005 ± 0.000 | 0.049 ± 0.001 | 0.009 ± 0.000 | - | - |
| batched | `grad_sum_batched_matmul_backward` | f64 | 1 | `2x2xbatch64 (native batch layout)` | - | 0.014 ± 0.000 | 0.006 ± 0.000 | 0.051 ± 0.001 | 0.012 ± 0.002 | - | - |
| batched | `grad_sum_batched_matmul_backward` | f64 | 1 | `4x4xbatch16 (native batch layout)` | - | 0.014 ± 0.000 | 0.006 ± 0.000 | 0.053 ± 0.001 | 0.015 ± 0.003 | - | - |
| batched | `grad_sum_batched_matmul_backward` | f64 | 1 | `4x4xbatch64 (native batch layout)` | - | 0.016 ± 0.000 | 0.008 ± 0.000 | 0.066 ± 0.002 | 0.022 ± 0.001 | - | - |
| batched | `grad_sum_batched_solve_backward` | f64 | 1 | `2x2xbatch16 (native batch layout),rhs=1` | - | 0.021 ± 0.000 | 0.020 ± 0.000 | 0.039 ± 0.001 | 0.016 ± 0.001 | - | - |
| batched | `grad_sum_batched_solve_backward` | f64 | 1 | `2x2xbatch64 (native batch layout),rhs=1` | - | 0.029 ± 0.000 | 0.036 ± 0.000 | 0.042 ± 0.003 | 0.027 ± 0.000 | - | - |
| batched | `grad_sum_batched_solve_backward` | f64 | 1 | `4x4xbatch16 (native batch layout),rhs=1` | - | 0.022 ± 0.000 | 0.022 ± 0.000 | 0.041 ± 0.002 | 0.017 ± 0.003 | - | - |
| batched | `grad_sum_batched_solve_backward` | f64 | 1 | `4x4xbatch64 (native batch layout),rhs=1` | - | 0.033 ± 0.000 | 0.047 ± 0.000 | 0.049 ± 0.003 | 0.037 ± 0.001 | - | - |
| large | `eigh` | f64 | 1 | `64x64` | - | 0.184 ± 0.006 | 0.180 ± 0.002 | 0.192 ± 0.004 | 0.210 ± 0.002 | - | - |
| large | `grad_sum_eigh_jvp` | f64 | 1 | `256x256` | - | 5.958 ± 0.097 | 4.619 ± 0.124 | 6.726 ± 0.358 | 4.978 ± 0.050 | - | - |
| large | `grad_sum_eigh_jvp` | f64 | 1 | `512x512` | - | 29.444 ± 0.446 | 23.249 ± 0.190 | 44.411 ± 0.407 | 30.713 ± 0.601 | - | - |
| large | `grad_sum_eigh_vjp` | f64 | 1 | `256x256` | - | 3.381 ± 0.030 | 4.540 ± 0.110 | 5.427 ± 0.074 | 5.093 ± 0.075 | - | - |
| large | `grad_sum_eigh_vjp` | f64 | 1 | `512x512` | - | 17.822 ± 0.138 | 23.152 ± 0.267 | 34.276 ± 0.476 | 30.307 ± 0.385 | - | - |
| large | `grad_sum_lu_jvp` | f64 | 1 | `256x256` | - | 3.670 ± 0.030 | 2.106 ± 0.021 | 8.543 ± 0.268 | 2.798 ± 0.057 | - | - |
| large | `grad_sum_lu_jvp` | f64 | 1 | `512x512` | - | 25.425 ± 0.437 | 13.328 ± 0.189 | 57.540 ± 0.555 | 18.951 ± 0.282 | - | - |
| large | `grad_sum_lu_vjp` | f64 | 1 | `256x256` | - | 3.454 ± 0.006 | 2.174 ± 0.033 | 4.246 ± 0.044 | 2.712 ± 0.068 | - | - |
| large | `grad_sum_lu_vjp` | f64 | 1 | `512x512` | - | 25.050 ± 0.097 | 15.237 ± 0.122 | 30.651 ± 0.542 | 19.454 ± 2.369 | - | - |
| large | `grad_sum_matmul` | f64 | 1 | `64x64` | - | 0.008 ± 0.000 | 0.007 ± 0.000 | 0.022 ± 0.001 | 0.022 ± 0.001 | - | - |
| large | `grad_sum_matmul_backward` | f64 | 1 | `64x64` | - | 0.029 ± 0.001 | 0.020 ± 0.000 | 0.071 ± 0.028 | 0.054 ± 0.002 | - | - |
| large | `grad_sum_qr_jvp` | f64 | 1 | `256x256` | - | 5.187 ± 0.054 | 3.359 ± 0.034 | 4.947 ± 1.464 | 3.788 ± 0.043 | - | - |
| large | `grad_sum_qr_jvp` | f64 | 1 | `512x512` | - | 35.673 ± 0.898 | 22.227 ± 0.118 | 36.565 ± 0.513 | 25.243 ± 0.411 | - | - |
| large | `grad_sum_qr_vjp` | f64 | 1 | `256x256` | - | 4.092 ± 0.048 | 3.298 ± 0.018 | 4.938 ± 0.036 | 3.796 ± 0.031 | - | - |
| large | `grad_sum_qr_vjp` | f64 | 1 | `512x512` | - | 29.536 ± 0.504 | 22.404 ± 0.217 | 36.865 ± 0.749 | 28.485 ± 0.303 | - | - |
| large | `grad_sum_solve_backward` | f64 | 1 | `64x64,rhs=1` | - | 0.033 ± 0.001 | 0.048 ± 0.000 | 0.058 ± 0.004 | 0.040 ± 0.007 | - | - |
| large | `grad_sum_solve_jvp` | f64 | 1 | `256x256,rhs=1` | - | 0.632 ± 0.003 | 0.439 ± 0.002 | 0.650 ± 0.009 | 0.372 ± 0.002 | - | - |
| large | `grad_sum_solve_jvp` | f64 | 1 | `512x512,rhs=1` | - | 2.497 ± 0.024 | 2.433 ± 0.011 | 3.470 ± 0.200 | 2.402 ± 0.011 | - | - |
| large | `grad_sum_solve_vjp` | f64 | 1 | `256x256,rhs=1` | - | 0.252 ± 0.005 | 0.437 ± 0.002 | 1.112 ± 0.022 | 0.373 ± 0.002 | - | - |
| large | `grad_sum_solve_vjp` | f64 | 1 | `512x512,rhs=1` | - | 1.281 ± 0.011 | 2.419 ± 0.025 | 5.727 ± 0.104 | 2.446 ± 0.015 | - | - |
| large | `grad_sum_svd_s_backward` | f64 | 1 | `64x64` | - | 0.355 ± 0.008 | 0.489 ± 0.005 | 0.412 ± 0.013 | 0.339 ± 0.004 | - | - |
| large | `grad_sum_svd_s_jvp` | f64 | 1 | `256x256` | - | 12.993 ± 0.082 | 10.005 ± 0.042 | 13.830 ± 0.215 | 8.749 ± 0.067 | - | - |
| large | `grad_sum_svd_s_jvp` | f64 | 1 | `512x512` | - | 79.747 ± 1.035 | 60.179 ± 0.446 | 87.629 ± 4.953 | 60.490 ± 1.156 | - | - |
| large | `grad_sum_svd_s_vjp` | f64 | 1 | `256x256` | - | 6.750 ± 0.017 | 10.073 ± 0.108 | 10.061 ± 0.082 | 8.763 ± 0.065 | - | - |
| large | `grad_sum_svd_s_vjp` | f64 | 1 | `512x512` | - | 40.651 ± 0.995 | 59.081 ± 0.656 | 67.018 ± 0.588 | 64.258 ± 1.002 | - | - |
| large | `matmul` | f64 | 1 | `128x128` | - | 0.038 ± 0.040 | 0.037 ± 0.001 | 0.137 ± 0.009 | 0.122 ± 0.006 | - | - |
| large | `matmul` | f64 | 1 | `256x256` | - | 0.274 ± 0.000 | 0.283 ± 0.003 | 0.725 ± 0.031 | 0.755 ± 0.019 | - | - |
| large | `matmul_rect` | f64 | 1 | `256x1024 * 1024x256` | - | 1.074 ± 0.003 | 1.108 ± 0.013 | 2.662 ± 0.053 | 2.829 ± 0.072 | - | - |
| large | `qr` | f64 | 1 | `64x64` | - | 0.043 ± 0.000 | 0.042 ± 0.000 | 0.078 ± 0.003 | 0.077 ± 0.011 | - | - |
| large | `solve` | f64 | 1 | `64x64,rhs=1` | - | 0.014 ± 0.000 | 0.013 ± 0.000 | 0.030 ± 0.000 | 0.028 ± 0.001 | - | - |
| large | `solve` | f64 | 1 | `64x64,rhs=16` | - | 0.018 ± 0.001 | 0.014 ± 0.000 | 0.032 ± 0.027 | 0.033 ± 0.003 | - | - |
| large | `solve` | f64 | 1 | `64x64,rhs=64` | - | 0.033 ± 0.000 | 0.021 ± 0.000 | 0.054 ± 0.001 | 0.082 ± 0.007 | - | - |
| large | `svd` | f64 | 1 | `64x64` | - | 0.329 ± 0.002 | 0.327 ± 0.003 | 0.367 ± 0.004 | 0.321 ± 0.002 | - | - |
| small | `eigh` | f64 | 1 | `2x2` | - | 0.004 ± 0.000 | 0.002 ± 0.000 | 0.004 ± 0.000 | 0.006 ± 0.000 | - | - |
| small | `eigh` | f64 | 1 | `4x4` | - | 0.004 ± 0.000 | 0.003 ± 0.000 | 0.005 ± 0.000 | 0.006 ± 0.000 | - | - |
| small | `eigh` | f64 | 1 | `8x8` | - | 0.006 ± 0.000 | 0.005 ± 0.000 | 0.008 ± 0.000 | 0.010 ± 0.000 | - | - |
| small | `einsum_ij_jk_ik` | f64 | 1 | `2x2` | - | 0.001 ± 0.000 | 0.004 ± 0.000 | 0.007 ± 0.000 | 0.063 ± 0.001 | - | - |
| small | `einsum_ij_jk_ik` | f64 | 1 | `4x4` | - | 0.001 ± 0.000 | 0.004 ± 0.000 | 0.007 ± 0.000 | 0.066 ± 0.000 | - | - |
| small | `einsum_ij_jk_ik` | f64 | 1 | `8x8` | - | 0.001 ± 0.000 | 0.004 ± 0.000 | 0.007 ± 0.000 | 0.071 ± 0.002 | - | - |
| small | `grad_sum_eigh_jvp` | f64 | 1 | `2x2` | - | 0.020 ± 0.000 | 0.012 ± 0.000 | 0.061 ± 0.002 | 0.006 ± 0.000 | - | - |
| small | `grad_sum_eigh_jvp` | f64 | 1 | `4x4` | - | 0.022 ± 0.000 | 0.013 ± 0.000 | 0.061 ± 0.001 | 0.007 ± 0.001 | - | - |
| small | `grad_sum_eigh_jvp` | f64 | 1 | `8x8` | - | 0.028 ± 0.000 | 0.018 ± 0.000 | 0.068 ± 0.056 | 0.010 ± 0.000 | - | - |
| small | `grad_sum_eigh_vjp` | f64 | 1 | `2x2` | - | 0.017 ± 0.000 | 0.010 ± 0.000 | 0.052 ± 0.002 | 0.006 ± 0.000 | - | - |
| small | `grad_sum_eigh_vjp` | f64 | 1 | `4x4` | - | 0.018 ± 0.000 | 0.012 ± 0.000 | 0.051 ± 0.001 | 0.007 ± 0.000 | - | - |
| small | `grad_sum_eigh_vjp` | f64 | 1 | `8x8` | - | 0.021 ± 0.000 | 0.016 ± 0.000 | 0.059 ± 0.085 | 0.010 ± 0.000 | - | - |
| small | `grad_sum_lu_jvp` | f64 | 1 | `2x2` | - | 0.048 ± 0.001 | 0.014 ± 0.000 | 0.100 ± 0.002 | 0.007 ± 0.000 | - | - |
| small | `grad_sum_lu_jvp` | f64 | 1 | `4x4` | - | 0.048 ± 0.000 | 0.015 ± 0.000 | 0.097 ± 0.001 | 0.007 ± 0.000 | - | - |
| small | `grad_sum_lu_jvp` | f64 | 1 | `8x8` | - | 0.051 ± 0.000 | 0.016 ± 0.000 | 0.098 ± 0.003 | 0.011 ± 0.000 | - | - |
| small | `grad_sum_lu_vjp` | f64 | 1 | `2x2` | - | 0.041 ± 0.000 | 0.013 ± 0.000 | 0.078 ± 0.000 | 0.007 ± 0.000 | - | - |
| small | `grad_sum_lu_vjp` | f64 | 1 | `4x4` | - | 0.042 ± 0.001 | 0.014 ± 0.000 | 0.077 ± 0.001 | 0.007 ± 0.000 | - | - |
| small | `grad_sum_lu_vjp` | f64 | 1 | `8x8` | - | 0.044 ± 0.000 | 0.015 ± 0.000 | 0.078 ± 0.002 | 0.012 ± 0.000 | - | - |
| small | `grad_sum_matmul_backward` | f64 | 1 | `2x2` | - | 0.014 ± 0.004 | 0.005 ± 0.000 | 0.020 ± 0.000 | 0.007 ± 0.001 | - | - |
| small | `grad_sum_matmul_backward` | f64 | 1 | `4x4` | - | 0.012 ± 0.000 | 0.005 ± 0.000 | 0.021 ± 0.000 | 0.008 ± 0.002 | - | - |
| small | `grad_sum_matmul_backward` | f64 | 1 | `8x8` | - | 0.013 ± 0.000 | 0.005 ± 0.000 | 0.020 ± 0.000 | 0.011 ± 0.002 | - | - |
| small | `grad_sum_qr_jvp` | f64 | 1 | `2x2` | - | 0.044 ± 0.000 | 0.019 ± 0.000 | 0.065 ± 0.001 | 0.006 ± 0.000 | - | - |
| small | `grad_sum_qr_jvp` | f64 | 1 | `4x4` | - | 0.046 ± 0.000 | 0.020 ± 0.000 | 0.071 ± 0.001 | 0.007 ± 0.000 | - | - |
| small | `grad_sum_qr_jvp` | f64 | 1 | `8x8` | - | 0.049 ± 0.001 | 0.022 ± 0.000 | 0.069 ± 0.001 | 0.011 ± 0.001 | - | - |
| small | `grad_sum_qr_vjp` | f64 | 1 | `2x2` | - | 0.041 ± 0.000 | 0.019 ± 0.000 | 0.071 ± 0.001 | 0.006 ± 0.000 | - | - |
| small | `grad_sum_qr_vjp` | f64 | 1 | `4x4` | - | 0.042 ± 0.000 | 0.020 ± 0.000 | 0.071 ± 0.002 | 0.007 ± 0.000 | - | - |
| small | `grad_sum_qr_vjp` | f64 | 1 | `8x8` | - | 0.044 ± 0.001 | 0.022 ± 0.000 | 0.070 ± 0.001 | 0.008 ± 0.001 | - | - |
| small | `grad_sum_solve_backward` | f64 | 1 | `2x2,rhs=1` | - | 0.025 ± 0.005 | 0.014 ± 0.000 | 0.032 ± 0.001 | 0.009 ± 0.000 | - | - |
| small | `grad_sum_solve_backward` | f64 | 1 | `4x4,rhs=1` | - | 0.018 ± 0.000 | 0.014 ± 0.000 | 0.033 ± 0.000 | 0.010 ± 0.003 | - | - |
| small | `grad_sum_solve_backward` | f64 | 1 | `8x8,rhs=1` | - | 0.019 ± 0.005 | 0.015 ± 0.000 | 0.032 ± 0.001 | 0.009 ± 0.001 | - | - |
| small | `grad_sum_solve_jvp` | f64 | 1 | `2x2,rhs=1` | - | 0.020 ± 0.000 | 0.009 ± 0.000 | 0.159 ± 0.002 | 0.006 ± 0.000 | - | - |
| small | `grad_sum_solve_jvp` | f64 | 1 | `4x4,rhs=1` | - | 0.021 ± 0.000 | 0.009 ± 0.000 | 0.158 ± 0.004 | 0.006 ± 0.000 | - | - |
| small | `grad_sum_solve_jvp` | f64 | 1 | `8x8,rhs=1` | - | 0.021 ± 0.000 | 0.010 ± 0.000 | 0.153 ± 0.002 | 0.007 ± 0.000 | - | - |
| small | `grad_sum_solve_vjp` | f64 | 1 | `2x2,rhs=1` | - | 0.018 ± 0.000 | 0.009 ± 0.000 | 0.067 ± 0.001 | 0.007 ± 0.000 | - | - |
| small | `grad_sum_solve_vjp` | f64 | 1 | `4x4,rhs=1` | - | 0.018 ± 0.000 | 0.009 ± 0.000 | 0.067 ± 0.001 | 0.007 ± 0.000 | - | - |
| small | `grad_sum_solve_vjp` | f64 | 1 | `8x8,rhs=1` | - | 0.019 ± 0.000 | 0.010 ± 0.000 | 0.067 ± 0.002 | 0.008 ± 0.000 | - | - |
| small | `grad_sum_svd_s_backward` | f64 | 1 | `2x2` | - | 0.021 ± 0.011 | 0.008 ± 0.000 | 0.023 ± 0.000 | 0.006 ± 0.000 | - | - |
| small | `grad_sum_svd_s_backward` | f64 | 1 | `4x4` | - | 0.017 ± 0.000 | 0.010 ± 0.000 | 0.026 ± 0.000 | 0.009 ± 0.002 | - | - |
| small | `grad_sum_svd_s_backward` | f64 | 1 | `8x8` | - | 0.022 ± 0.000 | 0.017 ± 0.000 | 0.031 ± 0.000 | 0.012 ± 0.000 | - | - |
| small | `grad_sum_svd_s_jvp` | f64 | 1 | `2x2` | - | 0.019 ± 0.000 | 0.008 ± 0.000 | 0.093 ± 0.001 | 0.007 ± 0.000 | - | - |
| small | `grad_sum_svd_s_jvp` | f64 | 1 | `4x4` | - | 0.022 ± 0.000 | 0.011 ± 0.000 | 0.095 ± 0.003 | 0.008 ± 0.000 | - | - |
| small | `grad_sum_svd_s_jvp` | f64 | 1 | `8x8` | - | 0.031 ± 0.000 | 0.018 ± 0.000 | 0.101 ± 0.001 | 0.013 ± 0.000 | - | - |
| small | `grad_sum_svd_s_vjp` | f64 | 1 | `2x2` | - | 0.015 ± 0.000 | 0.008 ± 0.000 | 0.054 ± 0.001 | 0.007 ± 0.000 | - | - |
| small | `grad_sum_svd_s_vjp` | f64 | 1 | `4x4` | - | 0.017 ± 0.000 | 0.011 ± 0.000 | 0.060 ± 0.002 | 0.008 ± 0.000 | - | - |
| small | `grad_sum_svd_s_vjp` | f64 | 1 | `8x8` | - | 0.022 ± 0.000 | 0.017 ± 0.000 | 0.065 ± 0.001 | 0.012 ± 0.002 | - | - |
| small | `matmul` | f64 | 1 | `2x2` | - | 0.001 ± 0.000 | 0.002 ± 0.000 | 0.001 ± 0.001 | 0.004 ± 0.000 | - | - |
| small | `matmul` | f64 | 1 | `32x32` | - | 0.002 ± 0.000 | 0.002 ± 0.000 | 0.005 ± 0.001 | 0.008 ± 0.001 | - | - |
| small | `matmul` | f64 | 1 | `4x4` | - | 0.001 ± 0.000 | 0.002 ± 0.000 | 0.001 ± 0.000 | 0.005 ± 0.000 | - | - |
| small | `matmul` | f64 | 1 | `64x64` | - | 0.006 ± 0.000 | 0.006 ± 0.000 | 0.029 ± 0.001 | 0.025 ± 0.002 | - | - |
| small | `matmul` | f64 | 1 | `8x8` | - | 0.001 ± 0.000 | 0.002 ± 0.000 | 0.002 ± 0.000 | 0.008 ± 0.000 | - | - |
| small | `qr` | f64 | 1 | `2x2` | - | 0.003 ± 0.000 | 0.002 ± 0.000 | 0.003 ± 0.000 | 0.006 ± 0.001 | - | - |
| small | `qr` | f64 | 1 | `4x4` | - | 0.003 ± 0.000 | 0.002 ± 0.000 | 0.003 ± 0.000 | 0.006 ± 0.000 | - | - |
| small | `qr` | f64 | 1 | `8x8` | - | 0.004 ± 0.000 | 0.003 ± 0.000 | 0.004 ± 0.001 | 0.008 ± 0.001 | - | - |
| small | `solve` | f64 | 1 | `2x2,rhs=1` | - | 0.006 ± 0.003 | 0.002 ± 0.000 | 0.009 ± 0.000 | 0.006 ± 0.001 | - | - |
| small | `solve` | f64 | 1 | `2x2,rhs=4` | - | 0.003 ± 0.000 | 0.002 ± 0.000 | 0.009 ± 0.000 | 0.006 ± 0.001 | - | - |
| small | `solve` | f64 | 1 | `4x4,rhs=1` | - | 0.003 ± 0.000 | 0.003 ± 0.000 | 0.008 ± 0.000 | 0.005 ± 0.001 | - | - |
| small | `solve` | f64 | 1 | `4x4,rhs=4` | - | 0.003 ± 0.000 | 0.003 ± 0.000 | 0.008 ± 0.000 | 0.005 ± 0.002 | - | - |
| small | `solve` | f64 | 1 | `8x8,rhs=1` | - | 0.004 ± 0.000 | 0.003 ± 0.000 | 0.009 ± 0.000 | 0.006 ± 0.001 | - | - |
| small | `solve` | f64 | 1 | `8x8,rhs=4` | - | 0.004 ± 0.000 | 0.003 ± 0.000 | 0.009 ± 0.000 | 0.007 ± 0.001 | - | - |
| small | `svd` | f64 | 1 | `2x2` | - | 0.004 ± 0.000 | 0.003 ± 0.000 | 0.005 ± 0.000 | 0.009 ± 0.001 | - | - |
| small | `svd` | f64 | 1 | `4x4` | - | 0.005 ± 0.000 | 0.004 ± 0.000 | 0.007 ± 0.000 | 0.009 ± 0.000 | - | - |
| small | `svd` | f64 | 1 | `8x8` | - | 0.009 ± 0.000 | 0.008 ± 0.000 | 0.012 ± 0.000 | 0.015 ± 0.001 | - | - |

### Cross-Backend Spread Audit

Rows with a successful cell more than 10x faster than the slowest successful cell are flagged for operation-specific review. This cross-backend spread check is a warning, not a correctness verdict.

- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=1, shape=`2x2xbatch16 (native batch layout)`): `tenferro-eager` is 50.5x faster than the slowest successful cell (`jax-cpu`, 0.067 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=1, shape=`2x2xbatch16 (native batch layout)`): `tenferro-trace` is 37.9x faster than the slowest successful cell (`jax-cpu`, 0.067 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=1, shape=`2x2xbatch64 (native batch layout)`): `tenferro-eager` is 63.8x faster than the slowest successful cell (`jax-cpu`, 0.084 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=1, shape=`2x2xbatch64 (native batch layout)`): `tenferro-trace` is 47.9x faster than the slowest successful cell (`jax-cpu`, 0.084 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=1, shape=`4x4xbatch16 (native batch layout)`): `tenferro-eager` is 55.0x faster than the slowest successful cell (`jax-cpu`, 0.085 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=1, shape=`4x4xbatch16 (native batch layout)`): `tenferro-trace` is 43.4x faster than the slowest successful cell (`jax-cpu`, 0.085 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=1, shape=`4x4xbatch64 (native batch layout)`): `tenferro-eager` is 40.5x faster than the slowest successful cell (`jax-cpu`, 0.087 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=1, shape=`4x4xbatch64 (native batch layout)`): `tenferro-trace` is 34.4x faster than the slowest successful cell (`jax-cpu`, 0.087 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/einsum_ij_jk_ik` (f64, threads=1, shape=`2x2`): `tenferro-eager` is 51.4x faster than the slowest successful cell (`jax-cpu`, 0.063 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/einsum_ij_jk_ik` (f64, threads=1, shape=`2x2`): `tenferro-trace` is 18.0x faster than the slowest successful cell (`jax-cpu`, 0.063 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/einsum_ij_jk_ik` (f64, threads=1, shape=`4x4`): `tenferro-eager` is 52.1x faster than the slowest successful cell (`jax-cpu`, 0.066 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/einsum_ij_jk_ik` (f64, threads=1, shape=`4x4`): `tenferro-trace` is 18.3x faster than the slowest successful cell (`jax-cpu`, 0.066 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/einsum_ij_jk_ik` (f64, threads=1, shape=`8x8`): `pytorch-cpu` is 10.4x faster than the slowest successful cell (`jax-cpu`, 0.071 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/einsum_ij_jk_ik` (f64, threads=1, shape=`8x8`): `tenferro-eager` is 50.6x faster than the slowest successful cell (`jax-cpu`, 0.071 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/einsum_ij_jk_ik` (f64, threads=1, shape=`8x8`): `tenferro-trace` is 19.5x faster than the slowest successful cell (`jax-cpu`, 0.071 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_eigh_jvp` (f64, threads=1, shape=`2x2`): `jax-cpu` is 10.6x faster than the slowest successful cell (`pytorch-cpu`, 0.061 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_lu_jvp` (f64, threads=1, shape=`2x2`): `jax-cpu` is 15.3x faster than the slowest successful cell (`pytorch-cpu`, 0.100 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_lu_jvp` (f64, threads=1, shape=`4x4`): `jax-cpu` is 14.5x faster than the slowest successful cell (`pytorch-cpu`, 0.097 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_lu_vjp` (f64, threads=1, shape=`2x2`): `jax-cpu` is 12.0x faster than the slowest successful cell (`pytorch-cpu`, 0.078 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_lu_vjp` (f64, threads=1, shape=`4x4`): `jax-cpu` is 10.7x faster than the slowest successful cell (`pytorch-cpu`, 0.077 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_qr_jvp` (f64, threads=1, shape=`2x2`): `jax-cpu` is 10.1x faster than the slowest successful cell (`pytorch-cpu`, 0.065 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_qr_jvp` (f64, threads=1, shape=`4x4`): `jax-cpu` is 10.5x faster than the slowest successful cell (`pytorch-cpu`, 0.071 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_qr_vjp` (f64, threads=1, shape=`2x2`): `jax-cpu` is 11.6x faster than the slowest successful cell (`pytorch-cpu`, 0.071 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_qr_vjp` (f64, threads=1, shape=`4x4`): `jax-cpu` is 10.2x faster than the slowest successful cell (`pytorch-cpu`, 0.071 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_solve_jvp` (f64, threads=1, shape=`2x2,rhs=1`): `jax-cpu` is 25.0x faster than the slowest successful cell (`pytorch-cpu`, 0.159 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_solve_jvp` (f64, threads=1, shape=`2x2,rhs=1`): `tenferro-trace` is 17.1x faster than the slowest successful cell (`pytorch-cpu`, 0.159 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_solve_jvp` (f64, threads=1, shape=`4x4,rhs=1`): `jax-cpu` is 24.7x faster than the slowest successful cell (`pytorch-cpu`, 0.158 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_solve_jvp` (f64, threads=1, shape=`4x4,rhs=1`): `tenferro-trace` is 17.0x faster than the slowest successful cell (`pytorch-cpu`, 0.158 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_solve_jvp` (f64, threads=1, shape=`8x8,rhs=1`): `jax-cpu` is 22.4x faster than the slowest successful cell (`pytorch-cpu`, 0.153 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_solve_jvp` (f64, threads=1, shape=`8x8,rhs=1`): `tenferro-trace` is 15.3x faster than the slowest successful cell (`pytorch-cpu`, 0.153 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_svd_s_jvp` (f64, threads=1, shape=`2x2`): `jax-cpu` is 14.4x faster than the slowest successful cell (`pytorch-cpu`, 0.093 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_svd_s_jvp` (f64, threads=1, shape=`2x2`): `tenferro-trace` is 11.1x faster than the slowest successful cell (`pytorch-cpu`, 0.093 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_svd_s_jvp` (f64, threads=1, shape=`4x4`): `jax-cpu` is 11.9x faster than the slowest successful cell (`pytorch-cpu`, 0.095 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.

### Physical Bound Audit

This independent check derives minimum logical bytes from dtype and shape for materializing public API operations, plus conservative operation FLOPs for reductions, Frobenius norms, matrix products, triangular solves, and recognized dense linalg families. Decorated shapes (`->`, `rhs=`, and `+`) are parsed explicitly. Operations whose touched region cannot be inferred conservatively from the reported shape are left unmodeled. It assumes at most 100 GB/s and 50 GFLOP/s per requested CPU thread, capped at 1000 GB/s and 3200 GFLOP/s. A cell more than 10x faster than the resulting lower bound is flagged. These deliberately generous ceilings are a sanity screen, not a performance gate.

No cell exceeded the conservative physical bound by more than 10x.

## Threads: 4

Source report: `data/results/amd-cpu/cpu/einsum/20261216_182113/cpu_ops_report.md`.


- Suite: `cpu/cpu_ops`
- Target profile: `amd-cpu`
- Suite file: `benchmarks/cpu/einsum.yaml`
- Run metadata: `data/results/amd-cpu/cpu/einsum/20261216_182113/run.yaml`
- Timestamp: `2026-12-16T18:21:13.580503+00:00`

Latest run: `./scripts/run_all.sh 4`.

This file is generated from one CPU ops run under `data/results/amd-cpu/cpu/einsum/20261216_182113`.

- tenferro-rs commit: `6ce8cc43bf5d78624d900c767fea7bc15be56bca`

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


- CSV: `data/results/amd-cpu/cpu/einsum/20261216_182113/cpu_ops_t4_20261216_182113.csv`

### CPU Benchmark Items

Small rows use time/memory-bounded batches, normalized per operation. Tenferro eager/trace share a CPU execution scope outside timing. Eager primal and backward rows reuse a borrowed session entered before sampling. A backward row times the forward pass plus `EagerTensor::backward` run through that session's engine, one operation per sample; its gradients are checked against scalar references before timing, and accumulated gradients are cleared after every sample, outside timing. Raw JSONL records contain batch durations and operation counts.

Median ± IQR (ms). Missing backends are shown as `-`.

| suite | benchmark | dtype | threads | shape | tenferro-rs direct API (ms) | tenferro-rs eager mode (ms) | tenferro-rs trace mode (ms) | PyTorch Python (ms) | JAX Python (XLA CPU) (ms) | Julia (Base/LinearAlgebra) (ms) | Julia (Strided.jl) (ms) |
|---|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|
| batched | `batched_eigh` | f64 | 4 | `2x2xbatch16 (native batch layout)` | - | 0.008 ± 0.000 | 0.007 ± 0.000 | 0.009 ± 0.000 | 0.011 ± 0.001 | - | - |
| batched | `batched_eigh` | f64 | 4 | `2x2xbatch64 (native batch layout)` | - | 0.021 ± 0.000 | 0.021 ± 0.000 | 0.021 ± 0.001 | 0.028 ± 0.006 | - | - |
| batched | `batched_eigh` | f64 | 4 | `4x4xbatch16 (native batch layout)` | - | 0.022 ± 0.000 | 0.020 ± 0.000 | 0.025 ± 0.000 | 0.029 ± 0.002 | - | - |
| batched | `batched_eigh` | f64 | 4 | `4x4xbatch64 (native batch layout)` | - | 0.080 ± 0.000 | 0.077 ± 0.000 | 0.082 ± 0.001 | 0.088 ± 0.003 | - | - |
| batched | `batched_matmul_ikb_kjb_ijb` | f64 | 4 | `2x2xbatch16 (native batch layout)` | - | 0.002 ± 0.000 | 0.002 ± 0.000 | 0.008 ± 0.005 | 0.067 ± 0.002 | - | - |
| batched | `batched_matmul_ikb_kjb_ijb` | f64 | 4 | `2x2xbatch64 (native batch layout)` | - | 0.002 ± 0.000 | 0.002 ± 0.000 | 0.010 ± 0.000 | 0.074 ± 0.004 | - | - |
| batched | `batched_matmul_ikb_kjb_ijb` | f64 | 4 | `4x4xbatch1024 (native batch layout)` | - | 0.016 ± 0.000 | 0.017 ± 0.001 | 0.059 ± 0.002 | 0.149 ± 0.006 | - | - |
| batched | `batched_matmul_ikb_kjb_ijb` | f64 | 4 | `4x4xbatch16 (native batch layout)` | - | 0.002 ± 0.000 | 0.002 ± 0.000 | 0.009 ± 0.000 | 0.075 ± 0.004 | - | - |
| batched | `batched_matmul_ikb_kjb_ijb` | f64 | 4 | `4x4xbatch64 (native batch layout)` | - | 0.003 ± 0.000 | 0.003 ± 0.000 | 0.013 ± 0.000 | 0.094 ± 0.022 | - | - |
| batched | `batched_qr` | f64 | 4 | `2x2xbatch16 (native batch layout)` | - | 0.006 ± 0.000 | 0.005 ± 0.000 | 0.010 ± 0.000 | 0.010 ± 0.001 | - | - |
| batched | `batched_qr` | f64 | 4 | `2x2xbatch64 (native batch layout)` | - | 0.013 ± 0.000 | 0.012 ± 0.000 | 0.018 ± 0.000 | 0.017 ± 0.001 | - | - |
| batched | `batched_qr` | f64 | 4 | `4x4xbatch16 (native batch layout)` | - | 0.009 ± 0.000 | 0.008 ± 0.000 | 0.014 ± 0.000 | 0.015 ± 0.000 | - | - |
| batched | `batched_qr` | f64 | 4 | `4x4xbatch64 (native batch layout)` | - | 0.027 ± 0.000 | 0.025 ± 0.000 | 0.034 ± 0.001 | 0.043 ± 0.001 | - | - |
| batched | `batched_solve` | f64 | 4 | `2x2xbatch16 (native batch layout),rhs=1` | - | 0.005 ± 0.000 | 0.004 ± 0.000 | 0.016 ± 0.001 | 0.010 ± 0.001 | - | - |
| batched | `batched_solve` | f64 | 4 | `2x2xbatch64 (native batch layout),rhs=1` | - | 0.010 ± 0.000 | 0.008 ± 0.000 | 0.019 ± 0.001 | 0.019 ± 0.001 | - | - |
| batched | `batched_solve` | f64 | 4 | `4x4xbatch16 (native batch layout),rhs=1` | - | 0.006 ± 0.000 | 0.005 ± 0.000 | 0.018 ± 0.000 | 0.012 ± 0.001 | - | - |
| batched | `batched_solve` | f64 | 4 | `4x4xbatch64 (native batch layout),rhs=1` | - | 0.013 ± 0.000 | 0.011 ± 0.000 | 0.022 ± 0.000 | 0.029 ± 0.001 | - | - |
| batched | `batched_svd` | f64 | 4 | `2x2xbatch16 (native batch layout)` | - | 0.013 ± 0.000 | 0.012 ± 0.000 | 0.017 ± 0.001 | 0.021 ± 0.001 | - | - |
| batched | `batched_svd` | f64 | 4 | `2x2xbatch64 (native batch layout)` | - | 0.041 ± 0.000 | 0.039 ± 0.000 | 0.046 ± 0.001 | 0.059 ± 0.003 | - | - |
| batched | `batched_svd` | f64 | 4 | `4x4xbatch16 (native batch layout)` | - | 0.034 ± 0.000 | 0.033 ± 0.000 | 0.045 ± 0.001 | 0.047 ± 0.002 | - | - |
| batched | `batched_svd` | f64 | 4 | `4x4xbatch64 (native batch layout)` | - | 0.129 ± 0.000 | 0.126 ± 0.001 | 0.159 ± 0.004 | 0.157 ± 0.003 | - | - |
| batched | `grad_sum_batched_matmul_backward` | f64 | 4 | `2x2xbatch16 (native batch layout)` | - | 0.015 ± 0.000 | 0.007 ± 0.000 | 0.051 ± 0.001 | 0.010 ± 0.001 | - | - |
| batched | `grad_sum_batched_matmul_backward` | f64 | 4 | `2x2xbatch64 (native batch layout)` | - | 0.016 ± 0.000 | 0.008 ± 0.000 | 0.057 ± 0.003 | 0.012 ± 0.002 | - | - |
| batched | `grad_sum_batched_matmul_backward` | f64 | 4 | `4x4xbatch16 (native batch layout)` | - | 0.016 ± 0.000 | 0.008 ± 0.000 | 0.056 ± 0.001 | 0.015 ± 0.001 | - | - |
| batched | `grad_sum_batched_matmul_backward` | f64 | 4 | `4x4xbatch64 (native batch layout)` | - | 0.019 ± 0.000 | 0.010 ± 0.000 | 0.069 ± 0.021 | 0.045 ± 0.009 | - | - |
| batched | `grad_sum_batched_solve_backward` | f64 | 4 | `2x2xbatch16 (native batch layout),rhs=1` | - | 0.023 ± 0.000 | 0.023 ± 0.000 | 0.064 ± 0.001 | 0.018 ± 0.001 | - | - |
| batched | `grad_sum_batched_solve_backward` | f64 | 4 | `2x2xbatch64 (native batch layout),rhs=1` | - | 0.031 ± 0.000 | 0.040 ± 0.000 | 0.066 ± 0.001 | 0.042 ± 0.001 | - | - |
| batched | `grad_sum_batched_solve_backward` | f64 | 4 | `4x4xbatch16 (native batch layout),rhs=1` | - | 0.024 ± 0.001 | 0.027 ± 0.000 | 0.065 ± 0.001 | 0.017 ± 0.002 | - | - |
| batched | `grad_sum_batched_solve_backward` | f64 | 4 | `4x4xbatch64 (native batch layout),rhs=1` | - | 0.035 ± 0.000 | 0.049 ± 0.000 | 0.073 ± 0.001 | 0.041 ± 0.002 | - | - |
| large | `eigh` | f64 | 4 | `64x64` | - | 0.179 ± 0.000 | 0.172 ± 0.001 | 0.187 ± 0.026 | 0.215 ± 0.004 | - | - |
| large | `grad_sum_eigh_jvp` | f64 | 4 | `256x256` | - | 7.027 ± 0.035 | 5.473 ± 0.132 | 7.448 ± 6.799 | 7.971 ± 0.182 | - | - |
| large | `grad_sum_eigh_jvp` | f64 | 4 | `512x512` | - | 16.236 ± 0.264 | 14.990 ± 0.055 | 28.137 ± 0.665 | 31.545 ± 1.217 | - | - |
| large | `grad_sum_eigh_vjp` | f64 | 4 | `256x256` | - | 3.754 ± 0.084 | 5.479 ± 0.220 | 3.611 ± 0.090 | 6.457 ± 1.074 | - | - |
| large | `grad_sum_eigh_vjp` | f64 | 4 | `512x512` | - | 9.643 ± 0.082 | 14.747 ± 0.025 | 19.098 ± 0.585 | 31.926 ± 4.799 | - | - |
| large | `grad_sum_lu_jvp` | f64 | 4 | `256x256` | - | 2.641 ± 0.040 | 1.641 ± 0.018 | 5.694 ± 0.288 | 2.907 ± 0.791 | - | - |
| large | `grad_sum_lu_jvp` | f64 | 4 | `512x512` | - | 15.918 ± 0.171 | 8.676 ± 0.038 | 35.106 ± 0.349 | 19.361 ± 3.284 | - | - |
| large | `grad_sum_lu_vjp` | f64 | 4 | `256x256` | - | 2.341 ± 0.008 | 1.688 ± 0.026 | 2.472 ± 0.051 | 3.242 ± 0.697 | - | - |
| large | `grad_sum_lu_vjp` | f64 | 4 | `512x512` | - | 14.524 ± 0.465 | 9.382 ± 0.028 | 17.535 ± 1.858 | 15.975 ± 4.287 | - | - |
| large | `grad_sum_matmul` | f64 | 4 | `64x64` | - | 0.017 ± 0.000 | 0.015 ± 0.000 | 0.023 ± 0.003 | 0.023 ± 0.002 | - | - |
| large | `grad_sum_matmul_backward` | f64 | 4 | `64x64` | - | 0.055 ± 0.000 | 0.041 ± 0.000 | 0.084 ± 0.002 | 0.057 ± 0.009 | - | - |
| large | `grad_sum_qr_jvp` | f64 | 4 | `256x256` | - | 3.692 ± 0.031 | 2.530 ± 0.015 | 3.505 ± 0.371 | 4.463 ± 2.913 | - | - |
| large | `grad_sum_qr_jvp` | f64 | 4 | `512x512` | - | 22.569 ± 0.189 | 14.336 ± 0.153 | 23.800 ± 0.500 | 31.888 ± 2.517 | - | - |
| large | `grad_sum_qr_vjp` | f64 | 4 | `256x256` | - | 2.802 ± 0.026 | 2.492 ± 0.011 | 4.147 ± 1.412 | 5.491 ± 1.407 | - | - |
| large | `grad_sum_qr_vjp` | f64 | 4 | `512x512` | - | 18.174 ± 0.378 | 13.961 ± 0.057 | 23.296 ± 0.640 | 30.763 ± 7.800 | - | - |
| large | `grad_sum_solve_backward` | f64 | 4 | `64x64,rhs=1` | - | 0.055 ± 0.001 | 0.094 ± 0.000 | 0.063 ± 0.001 | 0.039 ± 0.001 | - | - |
| large | `grad_sum_solve_jvp` | f64 | 4 | `256x256,rhs=1` | - | 0.466 ± 0.003 | 0.430 ± 0.005 | 1.495 ± 0.066 | 0.569 ± 0.139 | - | - |
| large | `grad_sum_solve_jvp` | f64 | 4 | `512x512,rhs=1` | - | 1.812 ± 0.021 | 1.782 ± 0.013 | 5.340 ± 3.894 | 1.992 ± 0.136 | - | - |
| large | `grad_sum_solve_vjp` | f64 | 4 | `256x256,rhs=1` | - | 0.262 ± 0.003 | 0.424 ± 0.002 | 0.662 ± 1.518 | 0.498 ± 0.022 | - | - |
| large | `grad_sum_solve_vjp` | f64 | 4 | `512x512,rhs=1` | - | 0.945 ± 0.006 | 1.762 ± 0.005 | 3.004 ± 2.604 | 2.008 ± 0.098 | - | - |
| large | `grad_sum_svd_s_backward` | f64 | 4 | `64x64` | - | 0.424 ± 0.014 | 0.563 ± 0.001 | 0.538 ± 0.061 | 0.562 ± 0.268 | - | - |
| large | `grad_sum_svd_s_jvp` | f64 | 4 | `256x256` | - | 13.547 ± 0.037 | 10.476 ± 0.026 | 10.802 ± 0.123 | 11.956 ± 1.917 | - | - |
| large | `grad_sum_svd_s_jvp` | f64 | 4 | `512x512` | - | 49.460 ± 0.229 | 38.551 ± 0.153 | 63.814 ± 4.375 | 66.191 ± 4.585 | - | - |
| large | `grad_sum_svd_s_vjp` | f64 | 4 | `256x256` | - | 7.212 ± 0.033 | 10.409 ± 0.035 | 9.528 ± 0.067 | 10.982 ± 0.165 | - | - |
| large | `grad_sum_svd_s_vjp` | f64 | 4 | `512x512` | - | 25.931 ± 0.413 | 38.540 ± 0.722 | 54.638 ± 1.251 | 66.596 ± 4.087 | - | - |
| large | `matmul` | f64 | 4 | `128x128` | - | 0.028 ± 0.000 | 0.035 ± 0.133 | 0.093 ± 0.003 | 0.103 ± 0.025 | - | - |
| large | `matmul` | f64 | 4 | `256x256` | - | 0.147 ± 0.001 | 0.184 ± 0.722 | 0.419 ± 0.022 | 0.509 ± 0.125 | - | - |
| large | `matmul_rect` | f64 | 4 | `256x1024 * 1024x256` | - | 0.606 ± 0.004 | 0.848 ± 2.638 | 1.602 ± 0.175 | 1.854 ± 0.033 | - | - |
| large | `qr` | f64 | 4 | `64x64` | - | 0.043 ± 0.000 | 0.041 ± 0.000 | 0.100 ± 0.001 | 0.079 ± 0.005 | - | - |
| large | `solve` | f64 | 4 | `64x64,rhs=1` | - | 0.028 ± 0.000 | 0.025 ± 0.000 | 0.030 ± 0.000 | 0.036 ± 0.001 | - | - |
| large | `solve` | f64 | 4 | `64x64,rhs=16` | - | 0.033 ± 0.001 | 0.027 ± 0.000 | 0.041 ± 0.001 | 0.078 ± 0.012 | - | - |
| large | `solve` | f64 | 4 | `64x64,rhs=64` | - | 0.053 ± 0.000 | 0.036 ± 0.000 | 0.058 ± 0.002 | 0.107 ± 0.017 | - | - |
| large | `svd` | f64 | 4 | `64x64` | - | 0.322 ± 0.001 | 0.318 ± 0.002 | 0.450 ± 0.005 | 0.460 ± 0.100 | - | - |
| small | `eigh` | f64 | 4 | `2x2` | - | 0.003 ± 0.000 | 0.003 ± 0.000 | 0.004 ± 0.000 | 0.007 ± 0.001 | - | - |
| small | `eigh` | f64 | 4 | `4x4` | - | 0.004 ± 0.000 | 0.004 ± 0.000 | 0.005 ± 0.000 | 0.009 ± 0.001 | - | - |
| small | `eigh` | f64 | 4 | `8x8` | - | 0.007 ± 0.000 | 0.006 ± 0.000 | 0.008 ± 0.001 | 0.012 ± 0.000 | - | - |
| small | `einsum_ij_jk_ik` | f64 | 4 | `2x2` | - | 0.002 ± 0.000 | 0.004 ± 0.000 | 0.007 ± 0.000 | 0.065 ± 0.001 | - | - |
| small | `einsum_ij_jk_ik` | f64 | 4 | `4x4` | - | 0.002 ± 0.000 | 0.004 ± 0.000 | 0.007 ± 0.005 | 0.065 ± 0.001 | - | - |
| small | `einsum_ij_jk_ik` | f64 | 4 | `8x8` | - | 0.002 ± 0.000 | 0.004 ± 0.000 | 0.008 ± 0.000 | 0.074 ± 0.002 | - | - |
| small | `grad_sum_eigh_jvp` | f64 | 4 | `2x2` | - | 0.026 ± 0.000 | 0.018 ± 0.000 | 0.059 ± 0.001 | 0.006 ± 0.000 | - | - |
| small | `grad_sum_eigh_jvp` | f64 | 4 | `4x4` | - | 0.028 ± 0.000 | 0.020 ± 0.000 | 0.062 ± 0.001 | 0.008 ± 0.000 | - | - |
| small | `grad_sum_eigh_jvp` | f64 | 4 | `8x8` | - | 0.033 ± 0.000 | 0.024 ± 0.000 | 0.066 ± 0.001 | 0.009 ± 0.001 | - | - |
| small | `grad_sum_eigh_vjp` | f64 | 4 | `2x2` | - | 0.022 ± 0.000 | 0.016 ± 0.000 | 0.050 ± 0.000 | 0.006 ± 0.000 | - | - |
| small | `grad_sum_eigh_vjp` | f64 | 4 | `4x4` | - | 0.023 ± 0.000 | 0.017 ± 0.000 | 0.052 ± 0.001 | 0.008 ± 0.000 | - | - |
| small | `grad_sum_eigh_vjp` | f64 | 4 | `8x8` | - | 0.026 ± 0.000 | 0.021 ± 0.000 | 0.054 ± 0.001 | 0.009 ± 0.001 | - | - |
| small | `grad_sum_lu_jvp` | f64 | 4 | `2x2` | - | 0.064 ± 0.001 | 0.022 ± 0.000 | 0.153 ± 0.003 | 0.007 ± 0.000 | - | - |
| small | `grad_sum_lu_jvp` | f64 | 4 | `4x4` | - | 0.065 ± 0.000 | 0.022 ± 0.000 | 0.151 ± 0.017 | 0.008 ± 0.000 | - | - |
| small | `grad_sum_lu_jvp` | f64 | 4 | `8x8` | - | 0.067 ± 0.000 | 0.023 ± 0.000 | 0.154 ± 0.002 | 0.012 ± 0.000 | - | - |
| small | `grad_sum_lu_vjp` | f64 | 4 | `2x2` | - | 0.055 ± 0.001 | 0.020 ± 0.000 | 0.115 ± 0.000 | 0.007 ± 0.000 | - | - |
| small | `grad_sum_lu_vjp` | f64 | 4 | `4x4` | - | 0.056 ± 0.000 | 0.020 ± 0.013 | 0.118 ± 0.000 | 0.007 ± 0.000 | - | - |
| small | `grad_sum_lu_vjp` | f64 | 4 | `8x8` | - | 0.058 ± 0.001 | 0.021 ± 0.000 | 0.116 ± 0.003 | 0.012 ± 0.000 | - | - |
| small | `grad_sum_matmul_backward` | f64 | 4 | `2x2` | - | 0.015 ± 0.000 | 0.007 ± 0.000 | 0.020 ± 0.000 | 0.009 ± 0.000 | - | - |
| small | `grad_sum_matmul_backward` | f64 | 4 | `4x4` | - | 0.015 ± 0.000 | 0.007 ± 0.000 | 0.021 ± 0.000 | 0.010 ± 0.001 | - | - |
| small | `grad_sum_matmul_backward` | f64 | 4 | `8x8` | - | 0.015 ± 0.001 | 0.007 ± 0.000 | 0.023 ± 0.000 | 0.012 ± 0.002 | - | - |
| small | `grad_sum_qr_jvp` | f64 | 4 | `2x2` | - | 0.063 ± 0.000 | 0.029 ± 0.000 | 0.102 ± 0.003 | 0.006 ± 0.000 | - | - |
| small | `grad_sum_qr_jvp` | f64 | 4 | `4x4` | - | 0.064 ± 0.001 | 0.030 ± 0.001 | 0.102 ± 0.001 | 0.008 ± 0.000 | - | - |
| small | `grad_sum_qr_jvp` | f64 | 4 | `8x8` | - | 0.067 ± 0.001 | 0.032 ± 0.000 | 0.106 ± 0.016 | 0.013 ± 0.000 | - | - |
| small | `grad_sum_qr_vjp` | f64 | 4 | `2x2` | - | 0.057 ± 0.000 | 0.029 ± 0.000 | 0.106 ± 0.002 | 0.006 ± 0.000 | - | - |
| small | `grad_sum_qr_vjp` | f64 | 4 | `4x4` | - | 0.058 ± 0.001 | 0.030 ± 0.000 | 0.106 ± 0.000 | 0.007 ± 0.000 | - | - |
| small | `grad_sum_qr_vjp` | f64 | 4 | `8x8` | - | 0.060 ± 0.000 | 0.031 ± 0.000 | 0.109 ± 0.003 | 0.011 ± 0.000 | - | - |
| small | `grad_sum_solve_backward` | f64 | 4 | `2x2,rhs=1` | - | 0.020 ± 0.000 | 0.019 ± 0.000 | 0.031 ± 0.000 | 0.011 ± 0.001 | - | - |
| small | `grad_sum_solve_backward` | f64 | 4 | `4x4,rhs=1` | - | 0.021 ± 0.000 | 0.019 ± 0.000 | 0.032 ± 0.000 | 0.012 ± 0.002 | - | - |
| small | `grad_sum_solve_backward` | f64 | 4 | `8x8,rhs=1` | - | 0.021 ± 0.000 | 0.020 ± 0.000 | 0.034 ± 0.001 | 0.014 ± 0.001 | - | - |
| small | `grad_sum_solve_jvp` | f64 | 4 | `2x2,rhs=1` | - | 0.024 ± 0.000 | 0.013 ± 0.000 | 0.157 ± 0.004 | 0.006 ± 0.000 | - | - |
| small | `grad_sum_solve_jvp` | f64 | 4 | `4x4,rhs=1` | - | 0.023 ± 0.000 | 0.013 ± 0.000 | 0.157 ± 0.002 | 0.007 ± 0.000 | - | - |
| small | `grad_sum_solve_jvp` | f64 | 4 | `8x8,rhs=1` | - | 0.024 ± 0.000 | 0.014 ± 0.000 | 0.159 ± 0.001 | 0.007 ± 0.000 | - | - |
| small | `grad_sum_solve_vjp` | f64 | 4 | `2x2,rhs=1` | - | 0.020 ± 0.000 | 0.013 ± 0.000 | 0.067 ± 0.019 | 0.007 ± 0.000 | - | - |
| small | `grad_sum_solve_vjp` | f64 | 4 | `4x4,rhs=1` | - | 0.020 ± 0.000 | 0.013 ± 0.000 | 0.067 ± 0.001 | 0.007 ± 0.000 | - | - |
| small | `grad_sum_solve_vjp` | f64 | 4 | `8x8,rhs=1` | - | 0.021 ± 0.000 | 0.014 ± 0.002 | 0.067 ± 0.001 | 0.008 ± 0.000 | - | - |
| small | `grad_sum_svd_s_backward` | f64 | 4 | `2x2` | - | 0.018 ± 0.000 | 0.011 ± 0.000 | 0.023 ± 0.000 | 0.008 ± 0.000 | - | - |
| small | `grad_sum_svd_s_backward` | f64 | 4 | `4x4` | - | 0.020 ± 0.001 | 0.014 ± 0.000 | 0.026 ± 0.000 | 0.012 ± 0.005 | - | - |
| small | `grad_sum_svd_s_backward` | f64 | 4 | `8x8` | - | 0.024 ± 0.000 | 0.020 ± 0.000 | 0.033 ± 0.000 | 0.016 ± 0.000 | - | - |
| small | `grad_sum_svd_s_jvp` | f64 | 4 | `2x2` | - | 0.022 ± 0.000 | 0.012 ± 0.000 | 0.089 ± 0.001 | 0.007 ± 0.000 | - | - |
| small | `grad_sum_svd_s_jvp` | f64 | 4 | `4x4` | - | 0.026 ± 0.001 | 0.015 ± 0.000 | 0.094 ± 0.002 | 0.009 ± 0.000 | - | - |
| small | `grad_sum_svd_s_jvp` | f64 | 4 | `8x8` | - | 0.034 ± 0.000 | 0.021 ± 0.000 | 0.103 ± 0.002 | 0.015 ± 0.001 | - | - |
| small | `grad_sum_svd_s_vjp` | f64 | 4 | `2x2` | - | 0.018 ± 0.000 | 0.011 ± 0.000 | 0.054 ± 0.001 | 0.007 ± 0.000 | - | - |
| small | `grad_sum_svd_s_vjp` | f64 | 4 | `4x4` | - | 0.020 ± 0.000 | 0.014 ± 0.000 | 0.058 ± 0.002 | 0.009 ± 0.000 | - | - |
| small | `grad_sum_svd_s_vjp` | f64 | 4 | `8x8` | - | 0.024 ± 0.000 | 0.020 ± 0.000 | 0.065 ± 0.001 | 0.014 ± 0.002 | - | - |
| small | `matmul` | f64 | 4 | `2x2` | - | 0.002 ± 0.000 | 0.002 ± 0.000 | 0.001 ± 0.000 | 0.007 ± 0.001 | - | - |
| small | `matmul` | f64 | 4 | `32x32` | - | 0.011 ± 0.000 | 0.011 ± 0.000 | 0.007 ± 0.001 | 0.009 ± 0.001 | - | - |
| small | `matmul` | f64 | 4 | `4x4` | - | 0.002 ± 0.000 | 0.002 ± 0.000 | 0.001 ± 0.000 | 0.006 ± 0.001 | - | - |
| small | `matmul` | f64 | 4 | `64x64` | - | 0.013 ± 0.000 | 0.013 ± 0.000 | 0.022 ± 0.002 | 0.034 ± 0.001 | - | - |
| small | `matmul` | f64 | 4 | `8x8` | - | 0.002 ± 0.000 | 0.002 ± 0.000 | 0.002 ± 0.000 | 0.008 ± 0.002 | - | - |
| small | `qr` | f64 | 4 | `2x2` | - | 0.003 ± 0.000 | 0.003 ± 0.000 | 0.005 ± 0.000 | 0.007 ± 0.001 | - | - |
| small | `qr` | f64 | 4 | `4x4` | - | 0.004 ± 0.000 | 0.003 ± 0.000 | 0.006 ± 0.000 | 0.008 ± 0.001 | - | - |
| small | `qr` | f64 | 4 | `8x8` | - | 0.004 ± 0.000 | 0.004 ± 0.000 | 0.007 ± 0.000 | 0.009 ± 0.001 | - | - |
| small | `solve` | f64 | 4 | `2x2,rhs=1` | - | 0.004 ± 0.000 | 0.003 ± 0.000 | 0.009 ± 0.000 | 0.007 ± 0.000 | - | - |
| small | `solve` | f64 | 4 | `2x2,rhs=4` | - | 0.004 ± 0.000 | 0.003 ± 0.000 | 0.009 ± 0.000 | 0.008 ± 0.001 | - | - |
| small | `solve` | f64 | 4 | `4x4,rhs=1` | - | 0.004 ± 0.000 | 0.003 ± 0.000 | 0.008 ± 0.000 | 0.007 ± 0.000 | - | - |
| small | `solve` | f64 | 4 | `4x4,rhs=4` | - | 0.004 ± 0.000 | 0.003 ± 0.000 | 0.008 ± 0.000 | 0.007 ± 0.000 | - | - |
| small | `solve` | f64 | 4 | `8x8,rhs=1` | - | 0.004 ± 0.000 | 0.003 ± 0.000 | 0.009 ± 0.000 | 0.008 ± 0.000 | - | - |
| small | `solve` | f64 | 4 | `8x8,rhs=4` | - | 0.004 ± 0.000 | 0.003 ± 0.000 | 0.010 ± 0.000 | 0.008 ± 0.001 | - | - |
| small | `svd` | f64 | 4 | `2x2` | - | 0.004 ± 0.000 | 0.003 ± 0.000 | 0.005 ± 0.001 | 0.009 ± 0.000 | - | - |
| small | `svd` | f64 | 4 | `4x4` | - | 0.005 ± 0.000 | 0.005 ± 0.000 | 0.007 ± 0.000 | 0.011 ± 0.005 | - | - |
| small | `svd` | f64 | 4 | `8x8` | - | 0.009 ± 0.000 | 0.009 ± 0.000 | 0.013 ± 0.000 | 0.016 ± 0.001 | - | - |

### Cross-Backend Spread Audit

Rows with a successful cell more than 10x faster than the slowest successful cell are flagged for operation-specific review. This cross-backend spread check is a warning, not a correctness verdict.

- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=4, shape=`2x2xbatch16 (native batch layout)`): `tenferro-eager` is 40.2x faster than the slowest successful cell (`jax-cpu`, 0.067 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=4, shape=`2x2xbatch16 (native batch layout)`): `tenferro-trace` is 28.4x faster than the slowest successful cell (`jax-cpu`, 0.067 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=4, shape=`2x2xbatch64 (native batch layout)`): `tenferro-eager` is 44.0x faster than the slowest successful cell (`jax-cpu`, 0.074 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=4, shape=`2x2xbatch64 (native batch layout)`): `tenferro-trace` is 32.9x faster than the slowest successful cell (`jax-cpu`, 0.074 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=4, shape=`4x4xbatch16 (native batch layout)`): `tenferro-eager` is 40.4x faster than the slowest successful cell (`jax-cpu`, 0.075 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=4, shape=`4x4xbatch16 (native batch layout)`): `tenferro-trace` is 31.2x faster than the slowest successful cell (`jax-cpu`, 0.075 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=4, shape=`4x4xbatch64 (native batch layout)`): `tenferro-eager` is 37.2x faster than the slowest successful cell (`jax-cpu`, 0.094 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=4, shape=`4x4xbatch64 (native batch layout)`): `tenferro-trace` is 30.6x faster than the slowest successful cell (`jax-cpu`, 0.094 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/einsum_ij_jk_ik` (f64, threads=4, shape=`2x2`): `tenferro-eager` is 37.0x faster than the slowest successful cell (`jax-cpu`, 0.065 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/einsum_ij_jk_ik` (f64, threads=4, shape=`2x2`): `tenferro-trace` is 15.9x faster than the slowest successful cell (`jax-cpu`, 0.065 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/einsum_ij_jk_ik` (f64, threads=4, shape=`4x4`): `tenferro-eager` is 36.3x faster than the slowest successful cell (`jax-cpu`, 0.065 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/einsum_ij_jk_ik` (f64, threads=4, shape=`4x4`): `tenferro-trace` is 15.9x faster than the slowest successful cell (`jax-cpu`, 0.065 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/einsum_ij_jk_ik` (f64, threads=4, shape=`8x8`): `tenferro-eager` is 37.5x faster than the slowest successful cell (`jax-cpu`, 0.074 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/einsum_ij_jk_ik` (f64, threads=4, shape=`8x8`): `tenferro-trace` is 17.7x faster than the slowest successful cell (`jax-cpu`, 0.074 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_eigh_jvp` (f64, threads=4, shape=`2x2`): `jax-cpu` is 10.1x faster than the slowest successful cell (`pytorch-cpu`, 0.059 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_lu_jvp` (f64, threads=4, shape=`2x2`): `jax-cpu` is 22.4x faster than the slowest successful cell (`pytorch-cpu`, 0.153 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_lu_jvp` (f64, threads=4, shape=`4x4`): `jax-cpu` is 19.6x faster than the slowest successful cell (`pytorch-cpu`, 0.151 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_lu_jvp` (f64, threads=4, shape=`8x8`): `jax-cpu` is 12.5x faster than the slowest successful cell (`pytorch-cpu`, 0.154 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_lu_vjp` (f64, threads=4, shape=`2x2`): `jax-cpu` is 17.6x faster than the slowest successful cell (`pytorch-cpu`, 0.115 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_lu_vjp` (f64, threads=4, shape=`4x4`): `jax-cpu` is 16.0x faster than the slowest successful cell (`pytorch-cpu`, 0.118 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_lu_vjp` (f64, threads=4, shape=`8x8`): `jax-cpu` is 10.1x faster than the slowest successful cell (`pytorch-cpu`, 0.116 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_qr_jvp` (f64, threads=4, shape=`2x2`): `jax-cpu` is 15.8x faster than the slowest successful cell (`pytorch-cpu`, 0.102 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_qr_jvp` (f64, threads=4, shape=`4x4`): `jax-cpu` is 13.6x faster than the slowest successful cell (`pytorch-cpu`, 0.102 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_qr_vjp` (f64, threads=4, shape=`2x2`): `jax-cpu` is 17.2x faster than the slowest successful cell (`pytorch-cpu`, 0.106 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_qr_vjp` (f64, threads=4, shape=`4x4`): `jax-cpu` is 14.8x faster than the slowest successful cell (`pytorch-cpu`, 0.106 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_qr_vjp` (f64, threads=4, shape=`8x8`): `jax-cpu` is 10.3x faster than the slowest successful cell (`pytorch-cpu`, 0.109 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_solve_jvp` (f64, threads=4, shape=`2x2,rhs=1`): `jax-cpu` is 24.3x faster than the slowest successful cell (`pytorch-cpu`, 0.157 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_solve_jvp` (f64, threads=4, shape=`2x2,rhs=1`): `tenferro-trace` is 12.0x faster than the slowest successful cell (`pytorch-cpu`, 0.157 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_solve_jvp` (f64, threads=4, shape=`4x4,rhs=1`): `jax-cpu` is 23.6x faster than the slowest successful cell (`pytorch-cpu`, 0.157 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_solve_jvp` (f64, threads=4, shape=`4x4,rhs=1`): `tenferro-trace` is 12.0x faster than the slowest successful cell (`pytorch-cpu`, 0.157 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_solve_jvp` (f64, threads=4, shape=`8x8,rhs=1`): `jax-cpu` is 22.4x faster than the slowest successful cell (`pytorch-cpu`, 0.159 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_solve_jvp` (f64, threads=4, shape=`8x8,rhs=1`): `tenferro-trace` is 11.6x faster than the slowest successful cell (`pytorch-cpu`, 0.159 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_svd_s_jvp` (f64, threads=4, shape=`2x2`): `jax-cpu` is 13.5x faster than the slowest successful cell (`pytorch-cpu`, 0.089 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_svd_s_jvp` (f64, threads=4, shape=`4x4`): `jax-cpu` is 10.8x faster than the slowest successful cell (`pytorch-cpu`, 0.094 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.

### Physical Bound Audit

This independent check derives minimum logical bytes from dtype and shape for materializing public API operations, plus conservative operation FLOPs for reductions, Frobenius norms, matrix products, triangular solves, and recognized dense linalg families. Decorated shapes (`->`, `rhs=`, and `+`) are parsed explicitly. Operations whose touched region cannot be inferred conservatively from the reported shape are left unmodeled. It assumes at most 100 GB/s and 50 GFLOP/s per requested CPU thread, capped at 1000 GB/s and 3200 GFLOP/s. A cell more than 10x faster than the resulting lower bound is flagged. These deliberately generous ceilings are a sanity screen, not a performance gate.

No cell exceeded the conservative physical bound by more than 10x.
