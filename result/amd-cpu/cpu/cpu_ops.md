# CPU Benchmark Results

- Target profile: `amd-cpu`
- tenferro-rs commit: `6ce8cc43bf5d78624d900c767fea7bc15be56bca`
- Benchmark commit: `eccd6659e476f186ac9c6166915b1efcbb1900d5`

Generated from the explicit runs below; each section retains its own provenance and thread settings.

## Threads: 1

Source report: `data/results/amd-cpu/cpu/einsum/20261217_175245/cpu_ops_report.md`.


- Suite: `cpu/cpu_ops`
- Target profile: `amd-cpu`
- Suite file: `benchmarks/cpu/einsum.yaml`
- Run metadata: `data/results/amd-cpu/cpu/einsum/20261217_175245/run.yaml`
- Timestamp: `2026-12-17T17:52:45.124312+00:00`

Latest run: `./scripts/run_all.sh 1`.

This file is generated from one CPU ops run under `data/results/amd-cpu/cpu/einsum/20261217_175245`.

- tenferro-rs commit: `6ce8cc43bf5d78624d900c767fea7bc15be56bca`

### CPU Information

- Model: `Intel(R) Xeon(R) 6973P-C`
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


- CSV: `data/results/amd-cpu/cpu/einsum/20261217_175245/cpu_ops_t1_20261217_175245.csv`

### CPU Benchmark Items

Small rows use time/memory-bounded batches, normalized per operation. Tenferro eager/trace share a CPU execution scope outside timing. Eager primal and backward rows reuse a borrowed session entered before sampling. A backward row times the forward pass plus `EagerTensor::backward` run through that session's engine, one operation per sample; its gradients are checked against scalar references before timing, and accumulated gradients are cleared after every sample, outside timing. Raw JSONL records contain batch durations and operation counts.

Median ± IQR (ms). Missing backends are shown as `-`.

| suite | benchmark | dtype | threads | shape | tenferro-rs direct API (ms) | tenferro-rs eager mode (ms) | tenferro-rs trace mode (ms) | PyTorch Python (ms) | JAX Python (XLA CPU) (ms) | Julia (Base/LinearAlgebra) (ms) | Julia (Strided.jl) (ms) |
|---|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|
| batched | `batched_eigh` | f64 | 1 | `2x2xbatch16 (native batch layout)` | - | 0.010 ± 0.000 | 0.009 ± 0.000 | 0.013 ± 0.001 | 0.014 ± 0.000 | - | - |
| batched | `batched_eigh` | f64 | 1 | `2x2xbatch64 (native batch layout)` | - | 0.028 ± 0.000 | 0.027 ± 0.000 | 0.031 ± 0.000 | 0.034 ± 0.000 | - | - |
| batched | `batched_eigh` | f64 | 1 | `4x4xbatch16 (native batch layout)` | - | 0.028 ± 0.000 | 0.027 ± 0.000 | 0.032 ± 0.001 | 0.033 ± 0.001 | - | - |
| batched | `batched_eigh` | f64 | 1 | `4x4xbatch64 (native batch layout)` | - | 0.101 ± 0.001 | 0.100 ± 0.001 | 0.106 ± 0.001 | 0.101 ± 0.028 | - | - |
| batched | `batched_matmul_ikb_kjb_ijb` | f64 | 1 | `2x2xbatch16 (native batch layout)` | - | 0.001 ± 0.000 | 0.002 ± 0.000 | 0.010 ± 0.000 | 0.103 ± 0.002 | - | - |
| batched | `batched_matmul_ikb_kjb_ijb` | f64 | 1 | `2x2xbatch64 (native batch layout)` | - | 0.002 ± 0.000 | 0.002 ± 0.000 | 0.013 ± 0.001 | 0.130 ± 0.011 | - | - |
| batched | `batched_matmul_ikb_kjb_ijb` | f64 | 1 | `4x4xbatch1024 (native batch layout)` | - | 0.025 ± 0.001 | 0.023 ± 0.004 | 0.134 ± 0.006 | 0.138 ± 0.002 | - | - |
| batched | `batched_matmul_ikb_kjb_ijb` | f64 | 1 | `4x4xbatch16 (native batch layout)` | - | 0.002 ± 0.000 | 0.003 ± 0.000 | 0.013 ± 0.001 | 0.119 ± 0.002 | - | - |
| batched | `batched_matmul_ikb_kjb_ijb` | f64 | 1 | `4x4xbatch64 (native batch layout)` | - | 0.003 ± 0.000 | 0.004 ± 0.000 | 0.020 ± 0.000 | 0.121 ± 0.006 | - | - |
| batched | `batched_qr` | f64 | 1 | `2x2xbatch16 (native batch layout)` | - | 0.007 ± 0.000 | 0.006 ± 0.000 | 0.008 ± 0.000 | 0.012 ± 0.001 | - | - |
| batched | `batched_qr` | f64 | 1 | `2x2xbatch64 (native batch layout)` | - | 0.018 ± 0.000 | 0.017 ± 0.000 | 0.017 ± 0.000 | 0.023 ± 0.001 | - | - |
| batched | `batched_qr` | f64 | 1 | `4x4xbatch16 (native batch layout)` | - | 0.012 ± 0.000 | 0.011 ± 0.001 | 0.016 ± 0.001 | 0.019 ± 0.001 | - | - |
| batched | `batched_qr` | f64 | 1 | `4x4xbatch64 (native batch layout)` | - | 0.036 ± 0.001 | 0.035 ± 0.000 | 0.045 ± 0.001 | 0.047 ± 0.005 | - | - |
| batched | `batched_solve` | f64 | 1 | `2x2xbatch16 (native batch layout),rhs=1` | - | 0.007 ± 0.000 | 0.005 ± 0.000 | 0.012 ± 0.000 | 0.013 ± 0.002 | - | - |
| batched | `batched_solve` | f64 | 1 | `2x2xbatch64 (native batch layout),rhs=1` | - | 0.013 ± 0.000 | 0.010 ± 0.000 | 0.016 ± 0.000 | 0.028 ± 0.000 | - | - |
| batched | `batched_solve` | f64 | 1 | `4x4xbatch16 (native batch layout),rhs=1` | - | 0.008 ± 0.000 | 0.007 ± 0.000 | 0.014 ± 0.000 | 0.015 ± 0.003 | - | - |
| batched | `batched_solve` | f64 | 1 | `4x4xbatch64 (native batch layout),rhs=1` | - | 0.018 ± 0.000 | 0.015 ± 0.000 | 0.018 ± 0.000 | 0.029 ± 0.002 | - | - |
| batched | `batched_svd` | f64 | 1 | `2x2xbatch16 (native batch layout)` | - | 0.015 ± 0.000 | 0.014 ± 0.000 | 0.021 ± 0.000 | 0.026 ± 0.001 | - | - |
| batched | `batched_svd` | f64 | 1 | `2x2xbatch64 (native batch layout)` | - | 0.047 ± 0.000 | 0.046 ± 0.000 | 0.063 ± 0.001 | 0.072 ± 0.001 | - | - |
| batched | `batched_svd` | f64 | 1 | `4x4xbatch16 (native batch layout)` | - | 0.044 ± 0.001 | 0.042 ± 0.000 | 0.060 ± 0.001 | 0.061 ± 0.001 | - | - |
| batched | `batched_svd` | f64 | 1 | `4x4xbatch64 (native batch layout)` | - | 0.162 ± 0.001 | 0.159 ± 0.002 | 0.215 ± 0.002 | 0.197 ± 0.003 | - | - |
| batched | `grad_sum_batched_matmul_backward` | f64 | 1 | `2x2xbatch16 (native batch layout)` | - | 0.017 ± 0.001 | 0.007 ± 0.000 | 0.069 ± 0.002 | 0.011 ± 0.001 | - | - |
| batched | `grad_sum_batched_matmul_backward` | f64 | 1 | `2x2xbatch64 (native batch layout)` | - | 0.019 ± 0.001 | 0.007 ± 0.000 | 0.073 ± 0.003 | 0.024 ± 0.012 | - | - |
| batched | `grad_sum_batched_matmul_backward` | f64 | 1 | `4x4xbatch16 (native batch layout)` | - | 0.019 ± 0.009 | 0.008 ± 0.000 | 0.075 ± 0.002 | 0.023 ± 0.001 | - | - |
| batched | `grad_sum_batched_matmul_backward` | f64 | 1 | `4x4xbatch64 (native batch layout)` | - | 0.023 ± 0.000 | 0.012 ± 0.001 | 0.097 ± 0.003 | 0.033 ± 0.002 | - | - |
| batched | `grad_sum_batched_solve_backward` | f64 | 1 | `2x2xbatch16 (native batch layout),rhs=1` | - | 0.029 ± 0.001 | 0.029 ± 0.000 | 0.055 ± 0.001 | 0.020 ± 0.001 | - | - |
| batched | `grad_sum_batched_solve_backward` | f64 | 1 | `2x2xbatch64 (native batch layout),rhs=1` | - | 0.040 ± 0.001 | 0.052 ± 0.001 | 0.063 ± 0.003 | 0.045 ± 0.006 | - | - |
| batched | `grad_sum_batched_solve_backward` | f64 | 1 | `4x4xbatch16 (native batch layout),rhs=1` | - | 0.033 ± 0.000 | 0.033 ± 0.001 | 0.058 ± 0.002 | 0.032 ± 0.002 | - | - |
| batched | `grad_sum_batched_solve_backward` | f64 | 1 | `4x4xbatch64 (native batch layout),rhs=1` | - | 0.049 ± 0.002 | 0.068 ± 0.002 | 0.070 ± 0.001 | 0.056 ± 0.009 | - | - |
| large | `eigh` | f64 | 1 | `64x64` | - | 0.281 ± 0.001 | 0.278 ± 0.002 | 0.226 ± 0.001 | 0.306 ± 0.019 | - | - |
| large | `grad_sum_eigh_jvp` | f64 | 1 | `256x256` | - | 10.620 ± 0.220 | 7.625 ± 0.360 | 5.903 ± 0.079 | 7.172 ± 0.103 | - | - |
| large | `grad_sum_eigh_jvp` | f64 | 1 | `512x512` | - | 55.149 ± 3.612 | 38.690 ± 0.236 | 35.353 ± 2.798 | 44.606 ± 1.859 | - | - |
| large | `grad_sum_eigh_vjp` | f64 | 1 | `256x256` | - | 5.947 ± 0.042 | 7.797 ± 0.081 | 4.894 ± 0.041 | 7.107 ± 0.082 | - | - |
| large | `grad_sum_eigh_vjp` | f64 | 1 | `512x512` | - | 37.057 ± 5.264 | 37.891 ± 0.167 | 26.835 ± 0.198 | 44.279 ± 1.049 | - | - |
| large | `grad_sum_lu_jvp` | f64 | 1 | `256x256` | - | 6.299 ± 0.019 | 3.501 ± 0.017 | 5.089 ± 0.080 | 5.245 ± 0.120 | - | - |
| large | `grad_sum_lu_jvp` | f64 | 1 | `512x512` | - | 50.293 ± 3.506 | 23.746 ± 0.177 | 41.764 ± 1.627 | 33.727 ± 1.009 | - | - |
| large | `grad_sum_lu_vjp` | f64 | 1 | `256x256` | - | 5.801 ± 0.043 | 3.628 ± 0.026 | 2.953 ± 0.019 | 4.917 ± 0.057 | - | - |
| large | `grad_sum_lu_vjp` | f64 | 1 | `512x512` | - | 44.822 ± 0.483 | 27.521 ± 0.440 | 22.280 ± 0.259 | 35.789 ± 2.372 | - | - |
| large | `grad_sum_matmul` | f64 | 1 | `64x64` | - | 0.014 ± 0.001 | 0.012 ± 0.000 | 0.022 ± 0.001 | 0.043 ± 0.005 | - | - |
| large | `grad_sum_matmul_backward` | f64 | 1 | `64x64` | - | 0.045 ± 0.005 | 0.035 ± 0.001 | 0.085 ± 0.001 | 0.082 ± 0.002 | - | - |
| large | `grad_sum_qr_jvp` | f64 | 1 | `256x256` | - | 8.990 ± 0.076 | 5.645 ± 0.031 | 4.122 ± 0.062 | 6.412 ± 0.439 | - | - |
| large | `grad_sum_qr_jvp` | f64 | 1 | `512x512` | - | 74.799 ± 2.611 | 41.668 ± 1.137 | 27.765 ± 0.496 | 39.487 ± 0.655 | - | - |
| large | `grad_sum_qr_vjp` | f64 | 1 | `256x256` | - | 7.070 ± 0.057 | 5.546 ± 0.025 | 4.033 ± 0.080 | 6.302 ± 0.185 | - | - |
| large | `grad_sum_qr_vjp` | f64 | 1 | `512x512` | - | 60.918 ± 0.373 | 39.309 ± 0.381 | 27.083 ± 0.766 | 46.372 ± 1.305 | - | - |
| large | `grad_sum_solve_backward` | f64 | 1 | `64x64,rhs=1` | - | 0.051 ± 0.003 | 0.073 ± 0.002 | 0.093 ± 0.007 | 0.058 ± 0.001 | - | - |
| large | `grad_sum_solve_jvp` | f64 | 1 | `256x256,rhs=1` | - | 0.892 ± 0.006 | 0.787 ± 0.008 | 0.867 ± 0.034 | 0.653 ± 0.004 | - | - |
| large | `grad_sum_solve_jvp` | f64 | 1 | `512x512,rhs=1` | - | 4.653 ± 0.058 | 4.407 ± 0.124 | 3.342 ± 0.065 | 3.763 ± 0.036 | - | - |
| large | `grad_sum_solve_vjp` | f64 | 1 | `256x256,rhs=1` | - | 0.498 ± 0.010 | 0.792 ± 0.012 | 1.343 ± 0.019 | 0.677 ± 0.032 | - | - |
| large | `grad_sum_solve_vjp` | f64 | 1 | `512x512,rhs=1` | - | 2.402 ± 0.029 | 4.339 ± 0.078 | 5.289 ± 0.090 | 3.686 ± 0.093 | - | - |
| large | `grad_sum_svd_s_backward` | f64 | 1 | `64x64` | - | 0.528 ± 0.015 | 0.732 ± 0.018 | 0.549 ± 0.053 | 0.517 ± 0.017 | - | - |
| large | `grad_sum_svd_s_jvp` | f64 | 1 | `256x256` | - | 20.405 ± 0.084 | 16.076 ± 0.764 | 10.808 ± 0.114 | 11.807 ± 0.218 | - | - |
| large | `grad_sum_svd_s_jvp` | f64 | 1 | `512x512` | - | 140.684 ± 2.686 | 105.477 ± 7.293 | 74.650 ± 4.151 | 81.604 ± 4.385 | - | - |
| large | `grad_sum_svd_s_vjp` | f64 | 1 | `256x256` | - | 10.618 ± 0.023 | 15.954 ± 0.199 | 8.848 ± 0.206 | 12.117 ± 0.143 | - | - |
| large | `grad_sum_svd_s_vjp` | f64 | 1 | `512x512` | - | 73.201 ± 0.940 | 101.517 ± 1.965 | 51.492 ± 0.994 | 88.304 ± 0.954 | - | - |
| large | `matmul` | f64 | 1 | `128x128` | - | 0.064 ± 0.002 | 0.062 ± 0.002 | 0.120 ± 0.002 | 0.159 ± 0.007 | - | - |
| large | `matmul` | f64 | 1 | `256x256` | - | 0.463 ± 0.020 | 0.461 ± 0.006 | 0.647 ± 0.006 | 1.237 ± 0.324 | - | - |
| large | `matmul_rect` | f64 | 1 | `256x1024 * 1024x256` | - | 1.832 ± 0.012 | 1.841 ± 0.006 | 2.082 ± 0.049 | 4.358 ± 0.124 | - | - |
| large | `qr` | f64 | 1 | `64x64` | - | 0.070 ± 0.001 | 0.067 ± 0.008 | 0.072 ± 0.002 | 0.090 ± 0.003 | - | - |
| large | `solve` | f64 | 1 | `64x64,rhs=1` | - | 0.022 ± 0.000 | 0.018 ± 0.001 | 0.039 ± 0.000 | 0.041 ± 0.006 | - | - |
| large | `solve` | f64 | 1 | `64x64,rhs=16` | - | 0.027 ± 0.000 | 0.026 ± 0.003 | 0.045 ± 0.004 | 0.060 ± 0.004 | - | - |
| large | `solve` | f64 | 1 | `64x64,rhs=64` | - | 0.053 ± 0.002 | 0.032 ± 0.000 | 0.063 ± 0.007 | 0.131 ± 0.004 | - | - |
| large | `svd` | f64 | 1 | `64x64` | - | 0.468 ± 0.004 | 0.475 ± 0.007 | 0.414 ± 0.003 | 0.459 ± 0.005 | - | - |
| small | `eigh` | f64 | 1 | `2x2` | - | 0.004 ± 0.000 | 0.003 ± 0.000 | 0.005 ± 0.000 | 0.008 ± 0.001 | - | - |
| small | `eigh` | f64 | 1 | `4x4` | - | 0.005 ± 0.000 | 0.004 ± 0.000 | 0.007 ± 0.000 | 0.010 ± 0.001 | - | - |
| small | `eigh` | f64 | 1 | `8x8` | - | 0.009 ± 0.000 | 0.007 ± 0.000 | 0.011 ± 0.000 | 0.015 ± 0.001 | - | - |
| small | `einsum_ij_jk_ik` | f64 | 1 | `2x2` | - | 0.001 ± 0.000 | 0.004 ± 0.000 | 0.009 ± 0.000 | 0.102 ± 0.003 | - | - |
| small | `einsum_ij_jk_ik` | f64 | 1 | `4x4` | - | 0.001 ± 0.000 | 0.005 ± 0.000 | 0.009 ± 0.000 | 0.104 ± 0.003 | - | - |
| small | `einsum_ij_jk_ik` | f64 | 1 | `8x8` | - | 0.002 ± 0.000 | 0.005 ± 0.000 | 0.010 ± 0.000 | 0.119 ± 0.004 | - | - |
| small | `grad_sum_eigh_jvp` | f64 | 1 | `2x2` | - | 0.031 ± 0.001 | 0.016 ± 0.000 | 0.097 ± 0.001 | 0.008 ± 0.000 | - | - |
| small | `grad_sum_eigh_jvp` | f64 | 1 | `4x4` | - | 0.033 ± 0.000 | 0.018 ± 0.000 | 0.097 ± 0.002 | 0.010 ± 0.000 | - | - |
| small | `grad_sum_eigh_jvp` | f64 | 1 | `8x8` | - | 0.042 ± 0.002 | 0.024 ± 0.001 | 0.102 ± 0.002 | 0.021 ± 0.001 | - | - |
| small | `grad_sum_eigh_vjp` | f64 | 1 | `2x2` | - | 0.026 ± 0.001 | 0.014 ± 0.000 | 0.088 ± 0.001 | 0.008 ± 0.000 | - | - |
| small | `grad_sum_eigh_vjp` | f64 | 1 | `4x4` | - | 0.026 ± 0.001 | 0.017 ± 0.000 | 0.091 ± 0.002 | 0.011 ± 0.000 | - | - |
| small | `grad_sum_eigh_vjp` | f64 | 1 | `8x8` | - | 0.031 ± 0.000 | 0.023 ± 0.001 | 0.094 ± 0.001 | 0.024 ± 0.001 | - | - |
| small | `grad_sum_lu_jvp` | f64 | 1 | `2x2` | - | 0.071 ± 0.002 | 0.019 ± 0.000 | 0.146 ± 0.004 | 0.009 ± 0.000 | - | - |
| small | `grad_sum_lu_jvp` | f64 | 1 | `4x4` | - | 0.069 ± 0.000 | 0.020 ± 0.000 | 0.146 ± 0.002 | 0.010 ± 0.000 | - | - |
| small | `grad_sum_lu_jvp` | f64 | 1 | `8x8` | - | 0.075 ± 0.001 | 0.022 ± 0.000 | 0.145 ± 0.001 | 0.025 ± 0.007 | - | - |
| small | `grad_sum_lu_vjp` | f64 | 1 | `2x2` | - | 0.067 ± 0.005 | 0.018 ± 0.000 | 0.123 ± 0.001 | 0.009 ± 0.001 | - | - |
| small | `grad_sum_lu_vjp` | f64 | 1 | `4x4` | - | 0.058 ± 0.001 | 0.019 ± 0.000 | 0.125 ± 0.001 | 0.011 ± 0.000 | - | - |
| small | `grad_sum_lu_vjp` | f64 | 1 | `8x8` | - | 0.063 ± 0.001 | 0.022 ± 0.001 | 0.125 ± 0.001 | 0.024 ± 0.001 | - | - |
| small | `grad_sum_matmul_backward` | f64 | 1 | `2x2` | - | 0.017 ± 0.011 | 0.007 ± 0.000 | 0.031 ± 0.000 | 0.010 ± 0.001 | - | - |
| small | `grad_sum_matmul_backward` | f64 | 1 | `4x4` | - | 0.017 ± 0.000 | 0.007 ± 0.000 | 0.033 ± 0.000 | 0.011 ± 0.002 | - | - |
| small | `grad_sum_matmul_backward` | f64 | 1 | `8x8` | - | 0.020 ± 0.003 | 0.007 ± 0.000 | 0.033 ± 0.001 | 0.022 ± 0.010 | - | - |
| small | `grad_sum_qr_jvp` | f64 | 1 | `2x2` | - | 0.068 ± 0.001 | 0.025 ± 0.000 | 0.108 ± 0.002 | 0.009 ± 0.000 | - | - |
| small | `grad_sum_qr_jvp` | f64 | 1 | `4x4` | - | 0.066 ± 0.000 | 0.026 ± 0.000 | 0.108 ± 0.002 | 0.010 ± 0.000 | - | - |
| small | `grad_sum_qr_jvp` | f64 | 1 | `8x8` | - | 0.075 ± 0.010 | 0.030 ± 0.002 | 0.110 ± 0.001 | 0.023 ± 0.000 | - | - |
| small | `grad_sum_qr_vjp` | f64 | 1 | `2x2` | - | 0.062 ± 0.001 | 0.026 ± 0.000 | 0.118 ± 0.004 | 0.009 ± 0.000 | - | - |
| small | `grad_sum_qr_vjp` | f64 | 1 | `4x4` | - | 0.061 ± 0.001 | 0.027 ± 0.000 | 0.118 ± 0.002 | 0.010 ± 0.000 | - | - |
| small | `grad_sum_qr_vjp` | f64 | 1 | `8x8` | - | 0.069 ± 0.001 | 0.029 ± 0.000 | 0.118 ± 0.002 | 0.021 ± 0.002 | - | - |
| small | `grad_sum_solve_backward` | f64 | 1 | `2x2,rhs=1` | - | 0.027 ± 0.010 | 0.019 ± 0.001 | 0.048 ± 0.001 | 0.014 ± 0.002 | - | - |
| small | `grad_sum_solve_backward` | f64 | 1 | `4x4,rhs=1` | - | 0.026 ± 0.001 | 0.019 ± 0.001 | 0.050 ± 0.001 | 0.015 ± 0.001 | - | - |
| small | `grad_sum_solve_backward` | f64 | 1 | `8x8,rhs=1` | - | 0.026 ± 0.001 | 0.021 ± 0.000 | 0.051 ± 0.001 | 0.015 ± 0.001 | - | - |
| small | `grad_sum_solve_jvp` | f64 | 1 | `2x2,rhs=1` | - | 0.030 ± 0.001 | 0.013 ± 0.000 | 0.233 ± 0.004 | 0.009 ± 0.000 | - | - |
| small | `grad_sum_solve_jvp` | f64 | 1 | `4x4,rhs=1` | - | 0.030 ± 0.000 | 0.013 ± 0.000 | 0.239 ± 0.009 | 0.009 ± 0.000 | - | - |
| small | `grad_sum_solve_jvp` | f64 | 1 | `8x8,rhs=1` | - | 0.032 ± 0.000 | 0.014 ± 0.000 | 0.232 ± 0.002 | 0.010 ± 0.000 | - | - |
| small | `grad_sum_solve_vjp` | f64 | 1 | `2x2,rhs=1` | - | 0.027 ± 0.001 | 0.013 ± 0.000 | 0.113 ± 0.002 | 0.010 ± 0.000 | - | - |
| small | `grad_sum_solve_vjp` | f64 | 1 | `4x4,rhs=1` | - | 0.026 ± 0.000 | 0.013 ± 0.000 | 0.112 ± 0.000 | 0.011 ± 0.000 | - | - |
| small | `grad_sum_solve_vjp` | f64 | 1 | `8x8,rhs=1` | - | 0.027 ± 0.001 | 0.014 ± 0.001 | 0.113 ± 0.001 | 0.012 ± 0.000 | - | - |
| small | `grad_sum_svd_s_backward` | f64 | 1 | `2x2` | - | 0.022 ± 0.001 | 0.011 ± 0.000 | 0.039 ± 0.001 | 0.010 ± 0.000 | - | - |
| small | `grad_sum_svd_s_backward` | f64 | 1 | `4x4` | - | 0.026 ± 0.001 | 0.014 ± 0.000 | 0.044 ± 0.001 | 0.013 ± 0.000 | - | - |
| small | `grad_sum_svd_s_backward` | f64 | 1 | `8x8` | - | 0.032 ± 0.001 | 0.024 ± 0.000 | 0.052 ± 0.002 | 0.026 ± 0.001 | - | - |
| small | `grad_sum_svd_s_jvp` | f64 | 1 | `2x2` | - | 0.028 ± 0.001 | 0.011 ± 0.000 | 0.137 ± 0.004 | 0.010 ± 0.000 | - | - |
| small | `grad_sum_svd_s_jvp` | f64 | 1 | `4x4` | - | 0.032 ± 0.000 | 0.015 ± 0.000 | 0.141 ± 0.004 | 0.012 ± 0.000 | - | - |
| small | `grad_sum_svd_s_jvp` | f64 | 1 | `8x8` | - | 0.046 ± 0.000 | 0.025 ± 0.000 | 0.150 ± 0.002 | 0.023 ± 0.001 | - | - |
| small | `grad_sum_svd_s_vjp` | f64 | 1 | `2x2` | - | 0.023 ± 0.000 | 0.011 ± 0.000 | 0.099 ± 0.012 | 0.010 ± 0.000 | - | - |
| small | `grad_sum_svd_s_vjp` | f64 | 1 | `4x4` | - | 0.025 ± 0.001 | 0.014 ± 0.000 | 0.099 ± 0.000 | 0.012 ± 0.000 | - | - |
| small | `grad_sum_svd_s_vjp` | f64 | 1 | `8x8` | - | 0.033 ± 0.005 | 0.024 ± 0.001 | 0.107 ± 0.001 | 0.025 ± 0.001 | - | - |
| small | `matmul` | f64 | 1 | `2x2` | - | 0.001 ± 0.000 | 0.002 ± 0.000 | 0.001 ± 0.000 | 0.008 ± 0.000 | - | - |
| small | `matmul` | f64 | 1 | `32x32` | - | 0.003 ± 0.000 | 0.004 ± 0.001 | 0.005 ± 0.000 | 0.016 ± 0.000 | - | - |
| small | `matmul` | f64 | 1 | `4x4` | - | 0.001 ± 0.000 | 0.002 ± 0.000 | 0.002 ± 0.000 | 0.007 ± 0.001 | - | - |
| small | `matmul` | f64 | 1 | `64x64` | - | 0.010 ± 0.001 | 0.011 ± 0.001 | 0.026 ± 0.001 | 0.033 ± 0.007 | - | - |
| small | `matmul` | f64 | 1 | `8x8` | - | 0.002 ± 0.000 | 0.002 ± 0.000 | 0.002 ± 0.000 | 0.015 ± 0.001 | - | - |
| small | `qr` | f64 | 1 | `2x2` | - | 0.004 ± 0.000 | 0.003 ± 0.000 | 0.004 ± 0.000 | 0.009 ± 0.001 | - | - |
| small | `qr` | f64 | 1 | `4x4` | - | 0.004 ± 0.000 | 0.003 ± 0.000 | 0.005 ± 0.000 | 0.010 ± 0.001 | - | - |
| small | `qr` | f64 | 1 | `8x8` | - | 0.005 ± 0.000 | 0.004 ± 0.000 | 0.006 ± 0.000 | 0.010 ± 0.000 | - | - |
| small | `solve` | f64 | 1 | `2x2,rhs=1` | - | 0.004 ± 0.000 | 0.003 ± 0.000 | 0.010 ± 0.000 | 0.009 ± 0.001 | - | - |
| small | `solve` | f64 | 1 | `2x2,rhs=4` | - | 0.005 ± 0.000 | 0.003 ± 0.000 | 0.010 ± 0.000 | 0.009 ± 0.001 | - | - |
| small | `solve` | f64 | 1 | `4x4,rhs=1` | - | 0.005 ± 0.001 | 0.004 ± 0.000 | 0.010 ± 0.000 | 0.008 ± 0.000 | - | - |
| small | `solve` | f64 | 1 | `4x4,rhs=4` | - | 0.004 ± 0.000 | 0.004 ± 0.000 | 0.010 ± 0.000 | 0.010 ± 0.001 | - | - |
| small | `solve` | f64 | 1 | `8x8,rhs=1` | - | 0.005 ± 0.000 | 0.004 ± 0.000 | 0.011 ± 0.000 | 0.009 ± 0.000 | - | - |
| small | `solve` | f64 | 1 | `8x8,rhs=4` | - | 0.005 ± 0.000 | 0.004 ± 0.000 | 0.013 ± 0.000 | 0.010 ± 0.001 | - | - |
| small | `svd` | f64 | 1 | `2x2` | - | 0.005 ± 0.000 | 0.004 ± 0.000 | 0.007 ± 0.000 | 0.011 ± 0.000 | - | - |
| small | `svd` | f64 | 1 | `4x4` | - | 0.007 ± 0.000 | 0.006 ± 0.000 | 0.011 ± 0.000 | 0.014 ± 0.001 | - | - |
| small | `svd` | f64 | 1 | `8x8` | - | 0.012 ± 0.000 | 0.011 ± 0.000 | 0.017 ± 0.000 | 0.020 ± 0.000 | - | - |

### Cross-Backend Spread Audit

Rows with a successful cell more than 10x faster than the slowest successful cell are flagged for operation-specific review. This cross-backend spread check is a warning, not a correctness verdict.

- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=1, shape=`2x2xbatch16 (native batch layout)`): `pytorch-cpu` is 10.7x faster than the slowest successful cell (`jax-cpu`, 0.103 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=1, shape=`2x2xbatch16 (native batch layout)`): `tenferro-eager` is 72.2x faster than the slowest successful cell (`jax-cpu`, 0.103 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=1, shape=`2x2xbatch16 (native batch layout)`): `tenferro-trace` is 47.0x faster than the slowest successful cell (`jax-cpu`, 0.103 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=1, shape=`2x2xbatch64 (native batch layout)`): `pytorch-cpu` is 10.3x faster than the slowest successful cell (`jax-cpu`, 0.130 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=1, shape=`2x2xbatch64 (native batch layout)`): `tenferro-eager` is 85.1x faster than the slowest successful cell (`jax-cpu`, 0.130 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=1, shape=`2x2xbatch64 (native batch layout)`): `tenferro-trace` is 59.4x faster than the slowest successful cell (`jax-cpu`, 0.130 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=1, shape=`4x4xbatch16 (native batch layout)`): `tenferro-eager` is 66.5x faster than the slowest successful cell (`jax-cpu`, 0.119 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=1, shape=`4x4xbatch16 (native batch layout)`): `tenferro-trace` is 47.5x faster than the slowest successful cell (`jax-cpu`, 0.119 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=1, shape=`4x4xbatch64 (native batch layout)`): `tenferro-eager` is 41.1x faster than the slowest successful cell (`jax-cpu`, 0.121 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=1, shape=`4x4xbatch64 (native batch layout)`): `tenferro-trace` is 33.5x faster than the slowest successful cell (`jax-cpu`, 0.121 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/einsum_ij_jk_ik` (f64, threads=1, shape=`2x2`): `pytorch-cpu` is 11.5x faster than the slowest successful cell (`jax-cpu`, 0.102 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/einsum_ij_jk_ik` (f64, threads=1, shape=`2x2`): `tenferro-eager` is 69.6x faster than the slowest successful cell (`jax-cpu`, 0.102 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/einsum_ij_jk_ik` (f64, threads=1, shape=`2x2`): `tenferro-trace` is 23.3x faster than the slowest successful cell (`jax-cpu`, 0.102 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/einsum_ij_jk_ik` (f64, threads=1, shape=`4x4`): `pytorch-cpu` is 11.6x faster than the slowest successful cell (`jax-cpu`, 0.104 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/einsum_ij_jk_ik` (f64, threads=1, shape=`4x4`): `tenferro-eager` is 71.4x faster than the slowest successful cell (`jax-cpu`, 0.104 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/einsum_ij_jk_ik` (f64, threads=1, shape=`4x4`): `tenferro-trace` is 22.8x faster than the slowest successful cell (`jax-cpu`, 0.104 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/einsum_ij_jk_ik` (f64, threads=1, shape=`8x8`): `pytorch-cpu` is 11.7x faster than the slowest successful cell (`jax-cpu`, 0.119 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/einsum_ij_jk_ik` (f64, threads=1, shape=`8x8`): `tenferro-eager` is 66.7x faster than the slowest successful cell (`jax-cpu`, 0.119 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/einsum_ij_jk_ik` (f64, threads=1, shape=`8x8`): `tenferro-trace` is 24.0x faster than the slowest successful cell (`jax-cpu`, 0.119 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_eigh_jvp` (f64, threads=1, shape=`2x2`): `jax-cpu` is 12.0x faster than the slowest successful cell (`pytorch-cpu`, 0.097 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_eigh_vjp` (f64, threads=1, shape=`2x2`): `jax-cpu` is 10.6x faster than the slowest successful cell (`pytorch-cpu`, 0.088 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_lu_jvp` (f64, threads=1, shape=`2x2`): `jax-cpu` is 15.6x faster than the slowest successful cell (`pytorch-cpu`, 0.146 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_lu_jvp` (f64, threads=1, shape=`4x4`): `jax-cpu` is 14.2x faster than the slowest successful cell (`pytorch-cpu`, 0.146 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_lu_vjp` (f64, threads=1, shape=`2x2`): `jax-cpu` is 13.2x faster than the slowest successful cell (`pytorch-cpu`, 0.123 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_lu_vjp` (f64, threads=1, shape=`4x4`): `jax-cpu` is 11.4x faster than the slowest successful cell (`pytorch-cpu`, 0.125 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_qr_jvp` (f64, threads=1, shape=`2x2`): `jax-cpu` is 11.9x faster than the slowest successful cell (`pytorch-cpu`, 0.108 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_qr_jvp` (f64, threads=1, shape=`4x4`): `jax-cpu` is 11.2x faster than the slowest successful cell (`pytorch-cpu`, 0.108 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_qr_vjp` (f64, threads=1, shape=`2x2`): `jax-cpu` is 13.6x faster than the slowest successful cell (`pytorch-cpu`, 0.118 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_qr_vjp` (f64, threads=1, shape=`4x4`): `jax-cpu` is 12.1x faster than the slowest successful cell (`pytorch-cpu`, 0.118 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_solve_jvp` (f64, threads=1, shape=`2x2,rhs=1`): `jax-cpu` is 25.4x faster than the slowest successful cell (`pytorch-cpu`, 0.233 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_solve_jvp` (f64, threads=1, shape=`2x2,rhs=1`): `tenferro-trace` is 18.0x faster than the slowest successful cell (`pytorch-cpu`, 0.233 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_solve_jvp` (f64, threads=1, shape=`4x4,rhs=1`): `jax-cpu` is 25.8x faster than the slowest successful cell (`pytorch-cpu`, 0.239 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_solve_jvp` (f64, threads=1, shape=`4x4,rhs=1`): `tenferro-trace` is 18.4x faster than the slowest successful cell (`pytorch-cpu`, 0.239 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_solve_jvp` (f64, threads=1, shape=`8x8,rhs=1`): `jax-cpu` is 23.2x faster than the slowest successful cell (`pytorch-cpu`, 0.232 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_solve_jvp` (f64, threads=1, shape=`8x8,rhs=1`): `tenferro-trace` is 16.4x faster than the slowest successful cell (`pytorch-cpu`, 0.232 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_solve_vjp` (f64, threads=1, shape=`2x2,rhs=1`): `jax-cpu` is 11.4x faster than the slowest successful cell (`pytorch-cpu`, 0.113 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_solve_vjp` (f64, threads=1, shape=`4x4,rhs=1`): `jax-cpu` is 10.4x faster than the slowest successful cell (`pytorch-cpu`, 0.112 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_svd_s_jvp` (f64, threads=1, shape=`2x2`): `jax-cpu` is 14.0x faster than the slowest successful cell (`pytorch-cpu`, 0.137 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_svd_s_jvp` (f64, threads=1, shape=`2x2`): `tenferro-trace` is 12.0x faster than the slowest successful cell (`pytorch-cpu`, 0.137 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_svd_s_jvp` (f64, threads=1, shape=`4x4`): `jax-cpu` is 11.9x faster than the slowest successful cell (`pytorch-cpu`, 0.141 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.

### Physical Bound Audit

This independent check derives minimum logical bytes from dtype and shape for materializing public API operations, plus conservative operation FLOPs for reductions, Frobenius norms, matrix products, triangular solves, and recognized dense linalg families. Decorated shapes (`->`, `rhs=`, and `+`) are parsed explicitly. Operations whose touched region cannot be inferred conservatively from the reported shape are left unmodeled. It assumes at most 100 GB/s and 50 GFLOP/s per requested CPU thread, capped at 1000 GB/s and 3200 GFLOP/s. A cell more than 10x faster than the resulting lower bound is flagged. These deliberately generous ceilings are a sanity screen, not a performance gate.

No cell exceeded the conservative physical bound by more than 10x.

## Threads: 4

Source report: `data/results/amd-cpu/cpu/einsum/20261217_182628/cpu_ops_report.md`.


- Suite: `cpu/cpu_ops`
- Target profile: `amd-cpu`
- Suite file: `benchmarks/cpu/einsum.yaml`
- Run metadata: `data/results/amd-cpu/cpu/einsum/20261217_182628/run.yaml`
- Timestamp: `2026-12-17T18:26:28.739531+00:00`

Latest run: `./scripts/run_all.sh 4`.

This file is generated from one CPU ops run under `data/results/amd-cpu/cpu/einsum/20261217_182628`.

- tenferro-rs commit: `6ce8cc43bf5d78624d900c767fea7bc15be56bca`

### CPU Information

- Model: `Intel(R) Xeon(R) 6973P-C`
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


- CSV: `data/results/amd-cpu/cpu/einsum/20261217_182628/cpu_ops_t4_20261217_182628.csv`

### CPU Benchmark Items

Small rows use time/memory-bounded batches, normalized per operation. Tenferro eager/trace share a CPU execution scope outside timing. Eager primal and backward rows reuse a borrowed session entered before sampling. A backward row times the forward pass plus `EagerTensor::backward` run through that session's engine, one operation per sample; its gradients are checked against scalar references before timing, and accumulated gradients are cleared after every sample, outside timing. Raw JSONL records contain batch durations and operation counts.

Median ± IQR (ms). Missing backends are shown as `-`.

| suite | benchmark | dtype | threads | shape | tenferro-rs direct API (ms) | tenferro-rs eager mode (ms) | tenferro-rs trace mode (ms) | PyTorch Python (ms) | JAX Python (XLA CPU) (ms) | Julia (Base/LinearAlgebra) (ms) | Julia (Strided.jl) (ms) |
|---|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|
| batched | `batched_eigh` | f64 | 4 | `2x2xbatch16 (native batch layout)` | - | 0.010 ± 0.000 | 0.009 ± 0.000 | 0.013 ± 0.000 | 0.014 ± 0.001 | - | - |
| batched | `batched_eigh` | f64 | 4 | `2x2xbatch64 (native batch layout)` | - | 0.028 ± 0.000 | 0.027 ± 0.000 | 0.031 ± 0.000 | 0.034 ± 0.006 | - | - |
| batched | `batched_eigh` | f64 | 4 | `4x4xbatch16 (native batch layout)` | - | 0.028 ± 0.000 | 0.027 ± 0.000 | 0.031 ± 0.000 | 0.034 ± 0.000 | - | - |
| batched | `batched_eigh` | f64 | 4 | `4x4xbatch64 (native batch layout)` | - | 0.109 ± 0.032 | 0.100 ± 0.000 | 0.105 ± 0.001 | 0.115 ± 0.001 | - | - |
| batched | `batched_matmul_ikb_kjb_ijb` | f64 | 4 | `2x2xbatch16 (native batch layout)` | - | 0.002 ± 0.000 | 0.002 ± 0.000 | 0.010 ± 0.000 | 0.106 ± 0.000 | - | - |
| batched | `batched_matmul_ikb_kjb_ijb` | f64 | 4 | `2x2xbatch64 (native batch layout)` | - | 0.002 ± 0.000 | 0.003 ± 0.000 | 0.013 ± 0.004 | 0.123 ± 0.008 | - | - |
| batched | `batched_matmul_ikb_kjb_ijb` | f64 | 4 | `4x4xbatch1024 (native batch layout)` | - | 0.019 ± 0.001 | 0.018 ± 0.000 | 0.098 ± 0.006 | 0.197 ± 0.030 | - | - |
| batched | `batched_matmul_ikb_kjb_ijb` | f64 | 4 | `4x4xbatch16 (native batch layout)` | - | 0.002 ± 0.000 | 0.003 ± 0.000 | 0.013 ± 0.000 | 0.124 ± 0.012 | - | - |
| batched | `batched_matmul_ikb_kjb_ijb` | f64 | 4 | `4x4xbatch64 (native batch layout)` | - | 0.003 ± 0.000 | 0.004 ± 0.000 | 0.021 ± 0.002 | 0.141 ± 0.009 | - | - |
| batched | `batched_qr` | f64 | 4 | `2x2xbatch16 (native batch layout)` | - | 0.008 ± 0.000 | 0.007 ± 0.000 | 0.014 ± 0.004 | 0.013 ± 0.001 | - | - |
| batched | `batched_qr` | f64 | 4 | `2x2xbatch64 (native batch layout)` | - | 0.018 ± 0.000 | 0.017 ± 0.000 | 0.024 ± 0.001 | 0.022 ± 0.001 | - | - |
| batched | `batched_qr` | f64 | 4 | `4x4xbatch16 (native batch layout)` | - | 0.012 ± 0.000 | 0.012 ± 0.000 | 0.021 ± 0.001 | 0.019 ± 0.001 | - | - |
| batched | `batched_qr` | f64 | 4 | `4x4xbatch64 (native batch layout)` | - | 0.038 ± 0.002 | 0.035 ± 0.001 | 0.060 ± 0.001 | 0.066 ± 0.003 | - | - |
| batched | `batched_solve` | f64 | 4 | `2x2xbatch16 (native batch layout),rhs=1` | - | 0.007 ± 0.000 | 0.006 ± 0.000 | 0.018 ± 0.001 | 0.012 ± 0.000 | - | - |
| batched | `batched_solve` | f64 | 4 | `2x2xbatch64 (native batch layout),rhs=1` | - | 0.014 ± 0.000 | 0.011 ± 0.000 | 0.024 ± 0.001 | 0.026 ± 0.001 | - | - |
| batched | `batched_solve` | f64 | 4 | `4x4xbatch16 (native batch layout),rhs=1` | - | 0.008 ± 0.000 | 0.007 ± 0.000 | 0.021 ± 0.001 | 0.015 ± 0.000 | - | - |
| batched | `batched_solve` | f64 | 4 | `4x4xbatch64 (native batch layout),rhs=1` | - | 0.022 ± 0.007 | 0.016 ± 0.000 | 0.028 ± 0.001 | 0.039 ± 0.003 | - | - |
| batched | `batched_svd` | f64 | 4 | `2x2xbatch16 (native batch layout)` | - | 0.016 ± 0.000 | 0.015 ± 0.000 | 0.021 ± 0.000 | 0.026 ± 0.001 | - | - |
| batched | `batched_svd` | f64 | 4 | `2x2xbatch64 (native batch layout)` | - | 0.047 ± 0.001 | 0.046 ± 0.000 | 0.060 ± 0.000 | 0.073 ± 0.004 | - | - |
| batched | `batched_svd` | f64 | 4 | `4x4xbatch16 (native batch layout)` | - | 0.043 ± 0.000 | 0.042 ± 0.000 | 0.059 ± 0.001 | 0.066 ± 0.008 | - | - |
| batched | `batched_svd` | f64 | 4 | `4x4xbatch64 (native batch layout)` | - | 0.162 ± 0.001 | 0.160 ± 0.002 | 0.213 ± 0.005 | 0.209 ± 0.004 | - | - |
| batched | `grad_sum_batched_matmul_backward` | f64 | 4 | `2x2xbatch16 (native batch layout)` | - | 0.019 ± 0.001 | 0.008 ± 0.000 | 0.069 ± 0.001 | 0.012 ± 0.002 | - | - |
| batched | `grad_sum_batched_matmul_backward` | f64 | 4 | `2x2xbatch64 (native batch layout)` | - | 0.020 ± 0.000 | 0.009 ± 0.000 | 0.074 ± 0.000 | 0.015 ± 0.001 | - | - |
| batched | `grad_sum_batched_matmul_backward` | f64 | 4 | `4x4xbatch16 (native batch layout)` | - | 0.021 ± 0.000 | 0.010 ± 0.000 | 0.075 ± 0.001 | 0.023 ± 0.002 | - | - |
| batched | `grad_sum_batched_matmul_backward` | f64 | 4 | `4x4xbatch64 (native batch layout)` | - | 0.025 ± 0.000 | 0.014 ± 0.001 | 0.098 ± 0.002 | 0.059 ± 0.003 | - | - |
| batched | `grad_sum_batched_solve_backward` | f64 | 4 | `2x2xbatch16 (native batch layout),rhs=1` | - | 0.033 ± 0.002 | 0.032 ± 0.000 | 0.071 ± 0.009 | 0.021 ± 0.001 | - | - |
| batched | `grad_sum_batched_solve_backward` | f64 | 4 | `2x2xbatch64 (native batch layout),rhs=1` | - | 0.046 ± 0.000 | 0.055 ± 0.001 | 0.081 ± 0.012 | 0.056 ± 0.001 | - | - |
| batched | `grad_sum_batched_solve_backward` | f64 | 4 | `4x4xbatch16 (native batch layout),rhs=1` | - | 0.035 ± 0.001 | 0.037 ± 0.000 | 0.073 ± 0.003 | 0.029 ± 0.001 | - | - |
| batched | `grad_sum_batched_solve_backward` | f64 | 4 | `4x4xbatch64 (native batch layout),rhs=1` | - | 0.048 ± 0.001 | 0.072 ± 0.001 | 0.092 ± 0.007 | 0.074 ± 0.005 | - | - |
| large | `eigh` | f64 | 4 | `64x64` | - | 0.284 ± 0.002 | 0.279 ± 0.002 | 0.201 ± 0.006 | 0.304 ± 0.011 | - | - |
| large | `grad_sum_eigh_jvp` | f64 | 4 | `256x256` | - | 11.387 ± 0.226 | 8.583 ± 0.345 | 4.596 ± 0.074 | 7.994 ± 1.293 | - | - |
| large | `grad_sum_eigh_jvp` | f64 | 4 | `512x512` | - | 29.798 ± 0.379 | 25.646 ± 0.213 | 23.820 ± 0.629 | 39.819 ± 6.548 | - | - |
| large | `grad_sum_eigh_vjp` | f64 | 4 | `256x256` | - | 6.153 ± 0.100 | 8.613 ± 0.255 | 3.939 ± 0.058 | 8.397 ± 0.767 | - | - |
| large | `grad_sum_eigh_vjp` | f64 | 4 | `512x512` | - | 18.322 ± 0.108 | 25.770 ± 0.370 | 17.213 ± 0.616 | 42.952 ± 3.869 | - | - |
| large | `grad_sum_lu_jvp` | f64 | 4 | `256x256` | - | 4.517 ± 0.018 | 2.874 ± 0.034 | 3.583 ± 0.030 | 5.444 ± 0.984 | - | - |
| large | `grad_sum_lu_jvp` | f64 | 4 | `512x512` | - | 27.520 ± 0.225 | 15.430 ± 0.117 | 25.035 ± 0.636 | 27.164 ± 7.051 | - | - |
| large | `grad_sum_lu_vjp` | f64 | 4 | `256x256` | - | 3.978 ± 0.102 | 2.944 ± 0.023 | 2.601 ± 0.137 | 5.277 ± 0.686 | - | - |
| large | `grad_sum_lu_vjp` | f64 | 4 | `512x512` | - | 24.754 ± 0.320 | 16.387 ± 0.315 | 13.455 ± 1.026 | 31.842 ± 5.605 | - | - |
| large | `grad_sum_matmul` | f64 | 4 | `64x64` | - | 0.019 ± 0.001 | 0.016 ± 0.001 | 0.024 ± 0.003 | 0.046 ± 0.003 | - | - |
| large | `grad_sum_matmul_backward` | f64 | 4 | `64x64` | - | 0.060 ± 0.001 | 0.044 ± 0.004 | 0.088 ± 0.014 | 0.096 ± 0.004 | - | - |
| large | `grad_sum_qr_jvp` | f64 | 4 | `256x256` | - | 6.139 ± 0.026 | 4.182 ± 0.027 | 3.079 ± 0.023 | 8.628 ± 0.553 | - | - |
| large | `grad_sum_qr_jvp` | f64 | 4 | `512x512` | - | 39.914 ± 0.364 | 25.781 ± 1.487 | 15.698 ± 0.293 | 42.943 ± 9.671 | - | - |
| large | `grad_sum_qr_vjp` | f64 | 4 | `256x256` | - | 4.701 ± 0.016 | 4.200 ± 0.046 | 3.013 ± 0.062 | 8.323 ± 2.183 | - | - |
| large | `grad_sum_qr_vjp` | f64 | 4 | `512x512` | - | 32.990 ± 0.114 | 23.913 ± 0.259 | 15.240 ± 0.274 | 50.686 ± 4.790 | - | - |
| large | `grad_sum_solve_backward` | f64 | 4 | `64x64,rhs=1` | - | 0.071 ± 0.004 | 0.124 ± 0.000 | 0.092 ± 0.002 | 0.079 ± 0.014 | - | - |
| large | `grad_sum_solve_jvp` | f64 | 4 | `256x256,rhs=1` | - | 0.980 ± 0.013 | 0.823 ± 0.007 | 0.814 ± 0.016 | 0.826 ± 0.065 | - | - |
| large | `grad_sum_solve_jvp` | f64 | 4 | `512x512,rhs=1` | - | 3.700 ± 0.027 | 3.558 ± 0.124 | 2.209 ± 1.217 | 3.660 ± 0.207 | - | - |
| large | `grad_sum_solve_vjp` | f64 | 4 | `256x256,rhs=1` | - | 0.529 ± 0.006 | 0.862 ± 0.013 | 0.994 ± 0.045 | 0.871 ± 0.071 | - | - |
| large | `grad_sum_solve_vjp` | f64 | 4 | `512x512,rhs=1` | - | 1.923 ± 0.013 | 3.526 ± 0.030 | 3.324 ± 0.090 | 3.262 ± 0.259 | - | - |
| large | `grad_sum_svd_s_backward` | f64 | 4 | `64x64` | - | 0.580 ± 0.023 | 0.744 ± 0.004 | 0.580 ± 0.003 | 0.855 ± 0.084 | - | - |
| large | `grad_sum_svd_s_jvp` | f64 | 4 | `256x256` | - | 20.628 ± 0.242 | 15.771 ± 0.044 | 9.570 ± 0.433 | 13.802 ± 0.925 | - | - |
| large | `grad_sum_svd_s_jvp` | f64 | 4 | `512x512` | - | 87.821 ± 0.373 | 69.777 ± 1.102 | 51.144 ± 3.076 | 81.297 ± 7.044 | - | - |
| large | `grad_sum_svd_s_vjp` | f64 | 4 | `256x256` | - | 10.805 ± 0.247 | 15.666 ± 0.149 | 7.919 ± 0.163 | 14.873 ± 2.075 | - | - |
| large | `grad_sum_svd_s_vjp` | f64 | 4 | `512x512` | - | 44.275 ± 0.320 | 67.583 ± 1.792 | 38.779 ± 4.977 | 84.465 ± 5.888 | - | - |
| large | `matmul` | f64 | 4 | `128x128` | - | 0.042 ± 0.002 | 0.046 ± 0.010 | 0.079 ± 0.004 | 0.157 ± 0.007 | - | - |
| large | `matmul` | f64 | 4 | `256x256` | - | 0.242 ± 0.003 | 0.247 ± 0.007 | 0.343 ± 0.010 | 0.713 ± 0.061 | - | - |
| large | `matmul_rect` | f64 | 4 | `256x1024 * 1024x256` | - | 0.940 ± 0.005 | 0.978 ± 0.006 | 1.157 ± 0.051 | 2.705 ± 0.106 | - | - |
| large | `qr` | f64 | 4 | `64x64` | - | 0.069 ± 0.000 | 0.068 ± 0.001 | 0.087 ± 0.004 | 0.108 ± 0.014 | - | - |
| large | `solve` | f64 | 4 | `64x64,rhs=1` | - | 0.038 ± 0.000 | 0.034 ± 0.001 | 0.038 ± 0.000 | 0.064 ± 0.005 | - | - |
| large | `solve` | f64 | 4 | `64x64,rhs=16` | - | 0.046 ± 0.002 | 0.041 ± 0.003 | 0.064 ± 0.003 | 0.110 ± 0.055 | - | - |
| large | `solve` | f64 | 4 | `64x64,rhs=64` | - | 0.084 ± 0.008 | 0.057 ± 0.001 | 0.079 ± 0.005 | 0.167 ± 0.022 | - | - |
| large | `svd` | f64 | 4 | `64x64` | - | 0.473 ± 0.004 | 0.467 ± 0.004 | 0.456 ± 0.006 | 0.670 ± 0.031 | - | - |
| small | `eigh` | f64 | 4 | `2x2` | - | 0.004 ± 0.000 | 0.004 ± 0.000 | 0.005 ± 0.000 | 0.008 ± 0.001 | - | - |
| small | `eigh` | f64 | 4 | `4x4` | - | 0.006 ± 0.000 | 0.005 ± 0.000 | 0.007 ± 0.000 | 0.011 ± 0.001 | - | - |
| small | `eigh` | f64 | 4 | `8x8` | - | 0.009 ± 0.000 | 0.008 ± 0.000 | 0.011 ± 0.001 | 0.015 ± 0.001 | - | - |
| small | `einsum_ij_jk_ik` | f64 | 4 | `2x2` | - | 0.002 ± 0.000 | 0.005 ± 0.000 | 0.009 ± 0.000 | 0.106 ± 0.007 | - | - |
| small | `einsum_ij_jk_ik` | f64 | 4 | `4x4` | - | 0.002 ± 0.000 | 0.005 ± 0.000 | 0.010 ± 0.002 | 0.105 ± 0.001 | - | - |
| small | `einsum_ij_jk_ik` | f64 | 4 | `8x8` | - | 0.002 ± 0.000 | 0.005 ± 0.000 | 0.010 ± 0.000 | 0.127 ± 0.014 | - | - |
| small | `grad_sum_eigh_jvp` | f64 | 4 | `2x2` | - | 0.033 ± 0.001 | 0.020 ± 0.001 | 0.101 ± 0.041 | 0.008 ± 0.000 | - | - |
| small | `grad_sum_eigh_jvp` | f64 | 4 | `4x4` | - | 0.037 ± 0.001 | 0.022 ± 0.001 | 0.097 ± 0.002 | 0.011 ± 0.000 | - | - |
| small | `grad_sum_eigh_jvp` | f64 | 4 | `8x8` | - | 0.046 ± 0.000 | 0.029 ± 0.000 | 0.103 ± 0.005 | 0.019 ± 0.001 | - | - |
| small | `grad_sum_eigh_vjp` | f64 | 4 | `2x2` | - | 0.028 ± 0.000 | 0.018 ± 0.000 | 0.087 ± 0.000 | 0.008 ± 0.000 | - | - |
| small | `grad_sum_eigh_vjp` | f64 | 4 | `4x4` | - | 0.030 ± 0.000 | 0.020 ± 0.001 | 0.092 ± 0.008 | 0.011 ± 0.000 | - | - |
| small | `grad_sum_eigh_vjp` | f64 | 4 | `8x8` | - | 0.035 ± 0.001 | 0.026 ± 0.001 | 0.093 ± 0.001 | 0.022 ± 0.003 | - | - |
| small | `grad_sum_lu_jvp` | f64 | 4 | `2x2` | - | 0.079 ± 0.000 | 0.024 ± 0.000 | 0.188 ± 0.003 | 0.009 ± 0.000 | - | - |
| small | `grad_sum_lu_jvp` | f64 | 4 | `4x4` | - | 0.080 ± 0.002 | 0.025 ± 0.000 | 0.190 ± 0.014 | 0.011 ± 0.000 | - | - |
| small | `grad_sum_lu_jvp` | f64 | 4 | `8x8` | - | 0.088 ± 0.003 | 0.027 ± 0.001 | 0.190 ± 0.004 | 0.018 ± 0.002 | - | - |
| small | `grad_sum_lu_vjp` | f64 | 4 | `2x2` | - | 0.066 ± 0.001 | 0.023 ± 0.000 | 0.151 ± 0.004 | 0.009 ± 0.000 | - | - |
| small | `grad_sum_lu_vjp` | f64 | 4 | `4x4` | - | 0.067 ± 0.001 | 0.023 ± 0.000 | 0.154 ± 0.001 | 0.011 ± 0.002 | - | - |
| small | `grad_sum_lu_vjp` | f64 | 4 | `8x8` | - | 0.073 ± 0.001 | 0.026 ± 0.001 | 0.153 ± 0.002 | 0.018 ± 0.002 | - | - |
| small | `grad_sum_matmul_backward` | f64 | 4 | `2x2` | - | 0.018 ± 0.000 | 0.008 ± 0.000 | 0.030 ± 0.000 | 0.012 ± 0.001 | - | - |
| small | `grad_sum_matmul_backward` | f64 | 4 | `4x4` | - | 0.019 ± 0.003 | 0.008 ± 0.000 | 0.037 ± 0.005 | 0.011 ± 0.002 | - | - |
| small | `grad_sum_matmul_backward` | f64 | 4 | `8x8` | - | 0.019 ± 0.001 | 0.008 ± 0.001 | 0.033 ± 0.001 | 0.016 ± 0.003 | - | - |
| small | `grad_sum_qr_jvp` | f64 | 4 | `2x2` | - | 0.076 ± 0.001 | 0.032 ± 0.001 | 0.139 ± 0.013 | 0.009 ± 0.000 | - | - |
| small | `grad_sum_qr_jvp` | f64 | 4 | `4x4` | - | 0.078 ± 0.001 | 0.033 ± 0.000 | 0.154 ± 0.009 | 0.010 ± 0.000 | - | - |
| small | `grad_sum_qr_jvp` | f64 | 4 | `8x8` | - | 0.087 ± 0.000 | 0.036 ± 0.000 | 0.147 ± 0.013 | 0.019 ± 0.001 | - | - |
| small | `grad_sum_qr_vjp` | f64 | 4 | `2x2` | - | 0.070 ± 0.000 | 0.032 ± 0.001 | 0.145 ± 0.020 | 0.009 ± 0.000 | - | - |
| small | `grad_sum_qr_vjp` | f64 | 4 | `4x4` | - | 0.071 ± 0.001 | 0.033 ± 0.000 | 0.141 ± 0.005 | 0.010 ± 0.000 | - | - |
| small | `grad_sum_qr_vjp` | f64 | 4 | `8x8` | - | 0.079 ± 0.001 | 0.036 ± 0.001 | 0.142 ± 0.001 | 0.018 ± 0.001 | - | - |
| small | `grad_sum_solve_backward` | f64 | 4 | `2x2,rhs=1` | - | 0.027 ± 0.000 | 0.027 ± 0.009 | 0.048 ± 0.000 | 0.013 ± 0.002 | - | - |
| small | `grad_sum_solve_backward` | f64 | 4 | `4x4,rhs=1` | - | 0.028 ± 0.001 | 0.023 ± 0.000 | 0.050 ± 0.000 | 0.014 ± 0.002 | - | - |
| small | `grad_sum_solve_backward` | f64 | 4 | `8x8,rhs=1` | - | 0.027 ± 0.000 | 0.024 ± 0.001 | 0.050 ± 0.000 | 0.017 ± 0.002 | - | - |
| small | `grad_sum_solve_jvp` | f64 | 4 | `2x2,rhs=1` | - | 0.032 ± 0.000 | 0.016 ± 0.000 | 0.236 ± 0.001 | 0.009 ± 0.000 | - | - |
| small | `grad_sum_solve_jvp` | f64 | 4 | `4x4,rhs=1` | - | 0.032 ± 0.000 | 0.016 ± 0.000 | 0.234 ± 0.002 | 0.009 ± 0.000 | - | - |
| small | `grad_sum_solve_jvp` | f64 | 4 | `8x8,rhs=1` | - | 0.034 ± 0.000 | 0.017 ± 0.000 | 0.235 ± 0.001 | 0.010 ± 0.000 | - | - |
| small | `grad_sum_solve_vjp` | f64 | 4 | `2x2,rhs=1` | - | 0.027 ± 0.001 | 0.016 ± 0.000 | 0.113 ± 0.002 | 0.010 ± 0.001 | - | - |
| small | `grad_sum_solve_vjp` | f64 | 4 | `4x4,rhs=1` | - | 0.028 ± 0.001 | 0.016 ± 0.000 | 0.114 ± 0.002 | 0.011 ± 0.000 | - | - |
| small | `grad_sum_solve_vjp` | f64 | 4 | `8x8,rhs=1` | - | 0.029 ± 0.001 | 0.017 ± 0.000 | 0.114 ± 0.004 | 0.012 ± 0.000 | - | - |
| small | `grad_sum_svd_s_backward` | f64 | 4 | `2x2` | - | 0.023 ± 0.000 | 0.013 ± 0.001 | 0.038 ± 0.000 | 0.010 ± 0.001 | - | - |
| small | `grad_sum_svd_s_backward` | f64 | 4 | `4x4` | - | 0.026 ± 0.002 | 0.016 ± 0.000 | 0.043 ± 0.001 | 0.013 ± 0.001 | - | - |
| small | `grad_sum_svd_s_backward` | f64 | 4 | `8x8` | - | 0.031 ± 0.001 | 0.026 ± 0.000 | 0.052 ± 0.001 | 0.023 ± 0.001 | - | - |
| small | `grad_sum_svd_s_jvp` | f64 | 4 | `2x2` | - | 0.030 ± 0.000 | 0.014 ± 0.000 | 0.133 ± 0.004 | 0.010 ± 0.000 | - | - |
| small | `grad_sum_svd_s_jvp` | f64 | 4 | `4x4` | - | 0.034 ± 0.000 | 0.018 ± 0.000 | 0.141 ± 0.002 | 0.013 ± 0.003 | - | - |
| small | `grad_sum_svd_s_jvp` | f64 | 4 | `8x8` | - | 0.047 ± 0.002 | 0.027 ± 0.000 | 0.150 ± 0.002 | 0.021 ± 0.000 | - | - |
| small | `grad_sum_svd_s_vjp` | f64 | 4 | `2x2` | - | 0.024 ± 0.001 | 0.013 ± 0.000 | 0.110 ± 0.020 | 0.010 ± 0.000 | - | - |
| small | `grad_sum_svd_s_vjp` | f64 | 4 | `4x4` | - | 0.026 ± 0.000 | 0.017 ± 0.000 | 0.099 ± 0.002 | 0.013 ± 0.000 | - | - |
| small | `grad_sum_svd_s_vjp` | f64 | 4 | `8x8` | - | 0.034 ± 0.001 | 0.026 ± 0.000 | 0.105 ± 0.001 | 0.022 ± 0.001 | - | - |
| small | `matmul` | f64 | 4 | `2x2` | - | 0.002 ± 0.000 | 0.002 ± 0.000 | 0.001 ± 0.000 | 0.007 ± 0.001 | - | - |
| small | `matmul` | f64 | 4 | `32x32` | - | 0.009 ± 0.000 | 0.009 ± 0.000 | 0.005 ± 0.000 | 0.014 ± 0.002 | - | - |
| small | `matmul` | f64 | 4 | `4x4` | - | 0.002 ± 0.000 | 0.002 ± 0.000 | 0.002 ± 0.000 | 0.007 ± 0.000 | - | - |
| small | `matmul` | f64 | 4 | `64x64` | - | 0.013 ± 0.000 | 0.012 ± 0.002 | 0.027 ± 0.002 | 0.044 ± 0.004 | - | - |
| small | `matmul` | f64 | 4 | `8x8` | - | 0.002 ± 0.000 | 0.003 ± 0.000 | 0.002 ± 0.000 | 0.010 ± 0.001 | - | - |
| small | `qr` | f64 | 4 | `2x2` | - | 0.004 ± 0.000 | 0.003 ± 0.000 | 0.009 ± 0.004 | 0.008 ± 0.000 | - | - |
| small | `qr` | f64 | 4 | `4x4` | - | 0.005 ± 0.000 | 0.004 ± 0.000 | 0.008 ± 0.000 | 0.009 ± 0.001 | - | - |
| small | `qr` | f64 | 4 | `8x8` | - | 0.006 ± 0.000 | 0.005 ± 0.000 | 0.010 ± 0.000 | 0.011 ± 0.000 | - | - |
| small | `solve` | f64 | 4 | `2x2,rhs=1` | - | 0.005 ± 0.000 | 0.004 ± 0.000 | 0.010 ± 0.000 | 0.008 ± 0.000 | - | - |
| small | `solve` | f64 | 4 | `2x2,rhs=4` | - | 0.005 ± 0.000 | 0.004 ± 0.000 | 0.010 ± 0.000 | 0.008 ± 0.001 | - | - |
| small | `solve` | f64 | 4 | `4x4,rhs=1` | - | 0.005 ± 0.000 | 0.004 ± 0.000 | 0.010 ± 0.000 | 0.008 ± 0.000 | - | - |
| small | `solve` | f64 | 4 | `4x4,rhs=4` | - | 0.005 ± 0.000 | 0.004 ± 0.000 | 0.010 ± 0.000 | 0.009 ± 0.001 | - | - |
| small | `solve` | f64 | 4 | `8x8,rhs=1` | - | 0.005 ± 0.000 | 0.004 ± 0.000 | 0.011 ± 0.000 | 0.009 ± 0.000 | - | - |
| small | `solve` | f64 | 4 | `8x8,rhs=4` | - | 0.005 ± 0.000 | 0.004 ± 0.000 | 0.013 ± 0.000 | 0.010 ± 0.000 | - | - |
| small | `svd` | f64 | 4 | `2x2` | - | 0.005 ± 0.000 | 0.005 ± 0.000 | 0.007 ± 0.001 | 0.011 ± 0.001 | - | - |
| small | `svd` | f64 | 4 | `4x4` | - | 0.007 ± 0.000 | 0.006 ± 0.000 | 0.010 ± 0.000 | 0.014 ± 0.001 | - | - |
| small | `svd` | f64 | 4 | `8x8` | - | 0.013 ± 0.000 | 0.012 ± 0.000 | 0.016 ± 0.000 | 0.021 ± 0.000 | - | - |

### Cross-Backend Spread Audit

Rows with a successful cell more than 10x faster than the slowest successful cell are flagged for operation-specific review. This cross-backend spread check is a warning, not a correctness verdict.

- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=4, shape=`2x2xbatch16 (native batch layout)`): `pytorch-cpu` is 10.9x faster than the slowest successful cell (`jax-cpu`, 0.106 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=4, shape=`2x2xbatch16 (native batch layout)`): `tenferro-eager` is 63.5x faster than the slowest successful cell (`jax-cpu`, 0.106 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=4, shape=`2x2xbatch16 (native batch layout)`): `tenferro-trace` is 44.8x faster than the slowest successful cell (`jax-cpu`, 0.106 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=4, shape=`2x2xbatch64 (native batch layout)`): `tenferro-eager` is 66.2x faster than the slowest successful cell (`jax-cpu`, 0.123 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=4, shape=`2x2xbatch64 (native batch layout)`): `tenferro-trace` is 49.1x faster than the slowest successful cell (`jax-cpu`, 0.123 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=4, shape=`4x4xbatch1024 (native batch layout)`): `tenferro-eager` is 10.6x faster than the slowest successful cell (`jax-cpu`, 0.197 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=4, shape=`4x4xbatch1024 (native batch layout)`): `tenferro-trace` is 11.0x faster than the slowest successful cell (`jax-cpu`, 0.197 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=4, shape=`4x4xbatch16 (native batch layout)`): `tenferro-eager` is 58.7x faster than the slowest successful cell (`jax-cpu`, 0.124 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=4, shape=`4x4xbatch16 (native batch layout)`): `tenferro-trace` is 43.6x faster than the slowest successful cell (`jax-cpu`, 0.124 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=4, shape=`4x4xbatch64 (native batch layout)`): `tenferro-eager` is 43.5x faster than the slowest successful cell (`jax-cpu`, 0.141 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=4, shape=`4x4xbatch64 (native batch layout)`): `tenferro-trace` is 35.0x faster than the slowest successful cell (`jax-cpu`, 0.141 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/einsum_ij_jk_ik` (f64, threads=4, shape=`2x2`): `pytorch-cpu` is 12.0x faster than the slowest successful cell (`jax-cpu`, 0.106 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/einsum_ij_jk_ik` (f64, threads=4, shape=`2x2`): `tenferro-eager` is 61.6x faster than the slowest successful cell (`jax-cpu`, 0.106 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/einsum_ij_jk_ik` (f64, threads=4, shape=`2x2`): `tenferro-trace` is 22.4x faster than the slowest successful cell (`jax-cpu`, 0.106 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/einsum_ij_jk_ik` (f64, threads=4, shape=`4x4`): `pytorch-cpu` is 11.0x faster than the slowest successful cell (`jax-cpu`, 0.105 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/einsum_ij_jk_ik` (f64, threads=4, shape=`4x4`): `tenferro-eager` is 61.7x faster than the slowest successful cell (`jax-cpu`, 0.105 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/einsum_ij_jk_ik` (f64, threads=4, shape=`4x4`): `tenferro-trace` is 21.9x faster than the slowest successful cell (`jax-cpu`, 0.105 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/einsum_ij_jk_ik` (f64, threads=4, shape=`8x8`): `pytorch-cpu` is 12.7x faster than the slowest successful cell (`jax-cpu`, 0.127 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/einsum_ij_jk_ik` (f64, threads=4, shape=`8x8`): `tenferro-eager` is 60.5x faster than the slowest successful cell (`jax-cpu`, 0.127 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/einsum_ij_jk_ik` (f64, threads=4, shape=`8x8`): `tenferro-trace` is 23.7x faster than the slowest successful cell (`jax-cpu`, 0.127 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_eigh_jvp` (f64, threads=4, shape=`2x2`): `jax-cpu` is 12.4x faster than the slowest successful cell (`pytorch-cpu`, 0.101 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_eigh_vjp` (f64, threads=4, shape=`2x2`): `jax-cpu` is 10.5x faster than the slowest successful cell (`pytorch-cpu`, 0.087 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_lu_jvp` (f64, threads=4, shape=`2x2`): `jax-cpu` is 20.3x faster than the slowest successful cell (`pytorch-cpu`, 0.188 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_lu_jvp` (f64, threads=4, shape=`4x4`): `jax-cpu` is 17.4x faster than the slowest successful cell (`pytorch-cpu`, 0.190 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_lu_jvp` (f64, threads=4, shape=`8x8`): `jax-cpu` is 10.7x faster than the slowest successful cell (`pytorch-cpu`, 0.190 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_lu_vjp` (f64, threads=4, shape=`2x2`): `jax-cpu` is 16.3x faster than the slowest successful cell (`pytorch-cpu`, 0.151 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_lu_vjp` (f64, threads=4, shape=`4x4`): `jax-cpu` is 14.0x faster than the slowest successful cell (`pytorch-cpu`, 0.154 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_qr_jvp` (f64, threads=4, shape=`2x2`): `jax-cpu` is 15.1x faster than the slowest successful cell (`pytorch-cpu`, 0.139 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_qr_jvp` (f64, threads=4, shape=`4x4`): `jax-cpu` is 14.8x faster than the slowest successful cell (`pytorch-cpu`, 0.154 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_qr_vjp` (f64, threads=4, shape=`2x2`): `jax-cpu` is 16.7x faster than the slowest successful cell (`pytorch-cpu`, 0.145 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_qr_vjp` (f64, threads=4, shape=`4x4`): `jax-cpu` is 14.0x faster than the slowest successful cell (`pytorch-cpu`, 0.141 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_solve_jvp` (f64, threads=4, shape=`2x2,rhs=1`): `jax-cpu` is 25.6x faster than the slowest successful cell (`pytorch-cpu`, 0.236 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_solve_jvp` (f64, threads=4, shape=`2x2,rhs=1`): `tenferro-trace` is 15.0x faster than the slowest successful cell (`pytorch-cpu`, 0.236 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_solve_jvp` (f64, threads=4, shape=`4x4,rhs=1`): `jax-cpu` is 24.9x faster than the slowest successful cell (`pytorch-cpu`, 0.234 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_solve_jvp` (f64, threads=4, shape=`4x4,rhs=1`): `tenferro-trace` is 14.8x faster than the slowest successful cell (`pytorch-cpu`, 0.234 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_solve_jvp` (f64, threads=4, shape=`8x8,rhs=1`): `jax-cpu` is 23.6x faster than the slowest successful cell (`pytorch-cpu`, 0.235 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_solve_jvp` (f64, threads=4, shape=`8x8,rhs=1`): `tenferro-trace` is 14.2x faster than the slowest successful cell (`pytorch-cpu`, 0.235 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_solve_vjp` (f64, threads=4, shape=`2x2,rhs=1`): `jax-cpu` is 11.4x faster than the slowest successful cell (`pytorch-cpu`, 0.113 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_solve_vjp` (f64, threads=4, shape=`4x4,rhs=1`): `jax-cpu` is 10.4x faster than the slowest successful cell (`pytorch-cpu`, 0.114 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_svd_s_jvp` (f64, threads=4, shape=`2x2`): `jax-cpu` is 13.7x faster than the slowest successful cell (`pytorch-cpu`, 0.133 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_svd_s_jvp` (f64, threads=4, shape=`4x4`): `jax-cpu` is 10.8x faster than the slowest successful cell (`pytorch-cpu`, 0.141 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_svd_s_vjp` (f64, threads=4, shape=`2x2`): `jax-cpu` is 11.0x faster than the slowest successful cell (`pytorch-cpu`, 0.110 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.

### Physical Bound Audit

This independent check derives minimum logical bytes from dtype and shape for materializing public API operations, plus conservative operation FLOPs for reductions, Frobenius norms, matrix products, triangular solves, and recognized dense linalg families. Decorated shapes (`->`, `rhs=`, and `+`) are parsed explicitly. Operations whose touched region cannot be inferred conservatively from the reported shape are left unmodeled. It assumes at most 100 GB/s and 50 GFLOP/s per requested CPU thread, capped at 1000 GB/s and 3200 GFLOP/s. A cell more than 10x faster than the resulting lower bound is flagged. These deliberately generous ceilings are a sanity screen, not a performance gate.

No cell exceeded the conservative physical bound by more than 10x.
