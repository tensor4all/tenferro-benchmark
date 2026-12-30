# CPU Benchmark Results

- Target profile: `amd-cpu`
- tenferro-rs commit: `99666418ed3522d8b4369101ccf3826fdb006a39`
- Benchmark commit: `67ff54bf243d39d5f3ff9253ded701fd1e06d6e1`

Generated from the explicit runs below; each section retains its own provenance and thread settings.

## Threads: 1

Source report: `data/results/amd-cpu/cpu/einsum/20261230_175201/cpu_ops_report.md`.


- Suite: `cpu/cpu_ops`
- Target profile: `amd-cpu`
- Suite file: `benchmarks/cpu/einsum.yaml`
- Run metadata: `data/results/amd-cpu/cpu/einsum/20261230_175201/run.yaml`
- Timestamp: `2026-12-30T17:52:01.364930+00:00`

Latest run: `./scripts/run_all.sh 1`.

This file is generated from one CPU ops run under `data/results/amd-cpu/cpu/einsum/20261230_175201`.

- tenferro-rs commit: `99666418ed3522d8b4369101ccf3826fdb006a39`

### CPU Information

- Model: `Intel(R) Xeon(R) 6975P-C`
- Vendor: `GenuineIntel`
- Logical CPUs: `4`
- Sockets: `1`
- Cores per socket: `2`
- Threads per core: `2`
- NUMA nodes: `1`
- Transparent huge pages: `madvise (always [madvise] never)`
- Transparent huge page defrag: `madvise (always defer defer+madvise [madvise] never)`
- Python platform: `Linux-7.0.0-1021-aws-x86_64-with-glibc2.39`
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


- CSV: `data/results/amd-cpu/cpu/einsum/20261230_175201/cpu_ops_t1_20261230_175201.csv`

### CPU Benchmark Items

Small rows use time/memory-bounded batches, normalized per operation. Tenferro eager/trace share a CPU execution scope outside timing. Eager primal and backward rows reuse a borrowed session entered before sampling. A backward row times the forward pass plus `EagerTensor::backward` run through that session's engine, one operation per sample; its gradients are checked against scalar references before timing, and accumulated gradients are cleared after every sample, outside timing. Raw JSONL records contain batch durations and operation counts.

Median ± IQR (ms). Missing backends are shown as `-`.

| suite | benchmark | dtype | threads | shape | tenferro-rs direct API (ms) | tenferro-rs eager mode (ms) | tenferro-rs trace mode (ms) | PyTorch Python (ms) | JAX Python (XLA CPU) (ms) | Julia (Base/LinearAlgebra) (ms) | Julia (Strided.jl) (ms) |
|---|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|
| batched | `batched_eigh` | f64 | 1 | `2x2xbatch16 (native batch layout)` | - | 0.009 ± 0.000 | 0.009 ± 0.000 | 0.011 ± 0.000 | 0.013 ± 0.000 | - | - |
| batched | `batched_eigh` | f64 | 1 | `2x2xbatch64 (native batch layout)` | - | 0.026 ± 0.000 | 0.025 ± 0.001 | 0.028 ± 0.000 | 0.024 ± 0.000 | - | - |
| batched | `batched_eigh` | f64 | 1 | `4x4xbatch16 (native batch layout)` | - | 0.025 ± 0.000 | 0.024 ± 0.000 | 0.028 ± 0.000 | 0.029 ± 0.000 | - | - |
| batched | `batched_eigh` | f64 | 1 | `4x4xbatch64 (native batch layout)` | - | 0.091 ± 0.001 | 0.090 ± 0.001 | 0.093 ± 0.001 | 0.092 ± 0.002 | - | - |
| batched | `batched_matmul_ikb_kjb_ijb` | f64 | 1 | `2x2xbatch16 (native batch layout)` | - | 0.001 ± 0.000 | 0.002 ± 0.000 | 0.009 ± 0.000 | 0.098 ± 0.001 | - | - |
| batched | `batched_matmul_ikb_kjb_ijb` | f64 | 1 | `2x2xbatch64 (native batch layout)` | - | 0.001 ± 0.000 | 0.002 ± 0.000 | 0.011 ± 0.000 | 0.104 ± 0.001 | - | - |
| batched | `batched_matmul_ikb_kjb_ijb` | f64 | 1 | `4x4xbatch1024 (native batch layout)` | - | 0.016 ± 0.001 | 0.013 ± 0.001 | 0.117 ± 0.007 | 0.118 ± 0.004 | - | - |
| batched | `batched_matmul_ikb_kjb_ijb` | f64 | 1 | `4x4xbatch16 (native batch layout)` | - | 0.002 ± 0.000 | 0.002 ± 0.000 | 0.011 ± 0.000 | 0.105 ± 0.003 | - | - |
| batched | `batched_matmul_ikb_kjb_ijb` | f64 | 1 | `4x4xbatch64 (native batch layout)` | - | 0.002 ± 0.000 | 0.003 ± 0.000 | 0.017 ± 0.000 | 0.106 ± 0.001 | - | - |
| batched | `batched_qr` | f64 | 1 | `2x2xbatch16 (native batch layout)` | - | 0.007 ± 0.000 | 0.006 ± 0.000 | 0.007 ± 0.000 | 0.011 ± 0.000 | - | - |
| batched | `batched_qr` | f64 | 1 | `2x2xbatch64 (native batch layout)` | - | 0.016 ± 0.000 | 0.016 ± 0.000 | 0.015 ± 0.000 | 0.020 ± 0.000 | - | - |
| batched | `batched_qr` | f64 | 1 | `4x4xbatch16 (native batch layout)` | - | 0.011 ± 0.000 | 0.010 ± 0.000 | 0.013 ± 0.000 | 0.018 ± 0.001 | - | - |
| batched | `batched_qr` | f64 | 1 | `4x4xbatch64 (native batch layout)` | - | 0.033 ± 0.000 | 0.033 ± 0.000 | 0.038 ± 0.001 | 0.043 ± 0.001 | - | - |
| batched | `batched_solve` | f64 | 1 | `2x2xbatch16 (native batch layout),rhs=1` | - | 0.006 ± 0.000 | 0.005 ± 0.000 | 0.011 ± 0.000 | 0.011 ± 0.000 | - | - |
| batched | `batched_solve` | f64 | 1 | `2x2xbatch64 (native batch layout),rhs=1` | - | 0.012 ± 0.000 | 0.010 ± 0.000 | 0.015 ± 0.000 | 0.018 ± 0.000 | - | - |
| batched | `batched_solve` | f64 | 1 | `4x4xbatch16 (native batch layout),rhs=1` | - | 0.007 ± 0.000 | 0.006 ± 0.000 | 0.012 ± 0.000 | 0.014 ± 0.000 | - | - |
| batched | `batched_solve` | f64 | 1 | `4x4xbatch64 (native batch layout),rhs=1` | - | 0.016 ± 0.000 | 0.014 ± 0.000 | 0.016 ± 0.000 | 0.026 ± 0.001 | - | - |
| batched | `batched_svd` | f64 | 1 | `2x2xbatch16 (native batch layout)` | - | 0.014 ± 0.000 | 0.014 ± 0.000 | 0.019 ± 0.000 | 0.022 ± 0.001 | - | - |
| batched | `batched_svd` | f64 | 1 | `2x2xbatch64 (native batch layout)` | - | 0.044 ± 0.000 | 0.043 ± 0.000 | 0.056 ± 0.000 | 0.062 ± 0.001 | - | - |
| batched | `batched_svd` | f64 | 1 | `4x4xbatch16 (native batch layout)` | - | 0.037 ± 0.000 | 0.036 ± 0.000 | 0.054 ± 0.000 | 0.052 ± 0.001 | - | - |
| batched | `batched_svd` | f64 | 1 | `4x4xbatch64 (native batch layout)` | - | 0.134 ± 0.001 | 0.134 ± 0.001 | 0.193 ± 0.001 | 0.180 ± 0.003 | - | - |
| batched | `grad_sum_batched_matmul_backward` | f64 | 1 | `2x2xbatch16 (native batch layout)` | - | 0.016 ± 0.000 | 0.006 ± 0.000 | 0.063 ± 0.001 | 0.010 ± 0.001 | - | - |
| batched | `grad_sum_batched_matmul_backward` | f64 | 1 | `2x2xbatch64 (native batch layout)` | - | 0.015 ± 0.000 | 0.007 ± 0.000 | 0.068 ± 0.001 | 0.019 ± 0.001 | - | - |
| batched | `grad_sum_batched_matmul_backward` | f64 | 1 | `4x4xbatch16 (native batch layout)` | - | 0.015 ± 0.003 | 0.007 ± 0.000 | 0.068 ± 0.000 | 0.019 ± 0.001 | - | - |
| batched | `grad_sum_batched_matmul_backward` | f64 | 1 | `4x4xbatch64 (native batch layout)` | - | 0.017 ± 0.000 | 0.009 ± 0.000 | 0.089 ± 0.001 | 0.028 ± 0.001 | - | - |
| batched | `grad_sum_batched_solve_backward` | f64 | 1 | `2x2xbatch16 (native batch layout),rhs=1` | - | 0.026 ± 0.001 | 0.030 ± 0.000 | 0.051 ± 0.001 | 0.019 ± 0.000 | - | - |
| batched | `grad_sum_batched_solve_backward` | f64 | 1 | `2x2xbatch64 (native batch layout),rhs=1` | - | 0.037 ± 0.006 | 0.053 ± 0.000 | 0.058 ± 0.001 | 0.035 ± 0.000 | - | - |
| batched | `grad_sum_batched_solve_backward` | f64 | 1 | `4x4xbatch16 (native batch layout),rhs=1` | - | 0.027 ± 0.007 | 0.034 ± 0.000 | 0.053 ± 0.000 | 0.019 ± 0.001 | - | - |
| batched | `grad_sum_batched_solve_backward` | f64 | 1 | `4x4xbatch64 (native batch layout),rhs=1` | - | 0.043 ± 0.001 | 0.068 ± 0.001 | 0.065 ± 0.000 | 0.048 ± 0.001 | - | - |
| large | `eigh` | f64 | 1 | `64x64` | - | 0.190 ± 0.002 | 0.173 ± 0.001 | 0.188 ± 0.000 | 0.258 ± 0.002 | - | - |
| large | `grad_sum_eigh_jvp` | f64 | 1 | `256x256` | - | 3.529 ± 0.019 | 5.335 ± 0.203 | 4.903 ± 0.075 | 6.008 ± 0.125 | - | - |
| large | `grad_sum_eigh_jvp` | f64 | 1 | `512x512` | - | 19.823 ± 0.432 | 29.723 ± 0.306 | 29.250 ± 0.265 | 39.140 ± 0.406 | - | - |
| large | `grad_sum_eigh_vjp` | f64 | 1 | `256x256` | - | 3.446 ± 0.034 | 5.254 ± 0.066 | 4.084 ± 0.016 | 5.978 ± 0.084 | - | - |
| large | `grad_sum_eigh_vjp` | f64 | 1 | `512x512` | - | 19.695 ± 0.120 | 29.742 ± 0.160 | 22.919 ± 0.167 | 38.597 ± 0.230 | - | - |
| large | `grad_sum_lu_jvp` | f64 | 1 | `256x256` | - | 5.107 ± 0.027 | 2.939 ± 0.025 | 4.178 ± 0.020 | 4.198 ± 0.049 | - | - |
| large | `grad_sum_lu_jvp` | f64 | 1 | `512x512` | - | 38.476 ± 0.331 | 19.471 ± 0.054 | 36.253 ± 0.563 | 29.017 ± 0.315 | - | - |
| large | `grad_sum_lu_vjp` | f64 | 1 | `256x256` | - | 5.087 ± 0.035 | 3.006 ± 0.027 | 2.465 ± 0.011 | 4.091 ± 0.058 | - | - |
| large | `grad_sum_lu_vjp` | f64 | 1 | `512x512` | - | 38.684 ± 0.408 | 23.526 ± 0.423 | 19.791 ± 0.306 | 30.670 ± 0.344 | - | - |
| large | `grad_sum_matmul` | f64 | 1 | `64x64` | - | 0.011 ± 0.000 | 0.010 ± 0.000 | 0.019 ± 0.000 | 0.032 ± 0.001 | - | - |
| large | `grad_sum_matmul_backward` | f64 | 1 | `64x64` | - | 0.039 ± 0.003 | 0.027 ± 0.000 | 0.065 ± 0.001 | 0.075 ± 0.000 | - | - |
| large | `grad_sum_qr_jvp` | f64 | 1 | `256x256` | - | 6.052 ± 0.066 | 4.113 ± 0.045 | 3.431 ± 0.066 | 5.413 ± 0.152 | - | - |
| large | `grad_sum_qr_jvp` | f64 | 1 | `512x512` | - | 55.424 ± 1.101 | 32.258 ± 0.584 | 23.796 ± 0.376 | 34.056 ± 0.616 | - | - |
| large | `grad_sum_qr_vjp` | f64 | 1 | `256x256` | - | 5.949 ± 0.059 | 4.090 ± 0.017 | 3.359 ± 0.062 | 5.358 ± 0.122 | - | - |
| large | `grad_sum_qr_vjp` | f64 | 1 | `512x512` | - | 54.285 ± 1.006 | 31.303 ± 0.149 | 23.637 ± 0.153 | 39.425 ± 0.414 | - | - |
| large | `grad_sum_solve_backward` | f64 | 1 | `64x64,rhs=1` | - | 0.131 ± 0.022 | 0.070 ± 0.001 | 0.082 ± 0.001 | 0.047 ± 0.001 | - | - |
| large | `grad_sum_solve_jvp` | f64 | 1 | `256x256,rhs=1` | - | 0.403 ± 0.002 | 0.636 ± 0.014 | 0.724 ± 0.023 | 0.540 ± 0.011 | - | - |
| large | `grad_sum_solve_jvp` | f64 | 1 | `512x512,rhs=1` | - | 1.906 ± 0.017 | 3.711 ± 0.027 | 2.970 ± 0.135 | 3.267 ± 0.093 | - | - |
| large | `grad_sum_solve_vjp` | f64 | 1 | `256x256,rhs=1` | - | 0.415 ± 0.006 | 0.649 ± 0.006 | 1.099 ± 0.032 | 0.563 ± 0.010 | - | - |
| large | `grad_sum_solve_vjp` | f64 | 1 | `512x512,rhs=1` | - | 1.869 ± 0.072 | 3.643 ± 0.092 | 4.534 ± 0.116 | 3.079 ± 0.085 | - | - |
| large | `grad_sum_svd_s_backward` | f64 | 1 | `64x64` | - | 0.447 ± 0.023 | 0.578 ± 0.003 | 0.444 ± 0.007 | 0.441 ± 0.005 | - | - |
| large | `grad_sum_svd_s_jvp` | f64 | 1 | `256x256` | - | 8.918 ± 0.085 | 13.165 ± 0.015 | 8.908 ± 0.311 | 10.080 ± 0.115 | - | - |
| large | `grad_sum_svd_s_jvp` | f64 | 1 | `512x512` | - | 65.230 ± 0.655 | 87.508 ± 1.257 | 61.398 ± 1.741 | 68.453 ± 0.433 | - | - |
| large | `grad_sum_svd_s_vjp` | f64 | 1 | `256x256` | - | 8.789 ± 0.066 | 13.063 ± 0.048 | 7.186 ± 0.080 | 11.332 ± 0.078 | - | - |
| large | `grad_sum_svd_s_vjp` | f64 | 1 | `512x512` | - | 58.803 ± 0.486 | 84.534 ± 0.301 | 45.303 ± 0.142 | 72.177 ± 1.141 | - | - |
| large | `matmul` | f64 | 1 | `128x128` | - | 0.052 ± 0.003 | 0.047 ± 0.001 | 0.098 ± 0.001 | 0.168 ± 0.006 | - | - |
| large | `matmul` | f64 | 1 | `256x256` | - | 0.370 ± 0.008 | 0.358 ± 0.006 | 0.526 ± 0.004 | 1.166 ± 0.018 | - | - |
| large | `matmul_rect` | f64 | 1 | `256x1024 * 1024x256` | - | 1.520 ± 0.055 | 1.479 ± 0.040 | 1.789 ± 0.179 | 3.937 ± 0.346 | - | - |
| large | `qr` | f64 | 1 | `64x64` | - | 0.054 ± 0.002 | 0.052 ± 0.001 | 0.055 ± 0.001 | 0.076 ± 0.003 | - | - |
| large | `solve` | f64 | 1 | `64x64,rhs=1` | - | 0.032 ± 0.001 | 0.017 ± 0.001 | 0.034 ± 0.000 | 0.035 ± 0.001 | - | - |
| large | `solve` | f64 | 1 | `64x64,rhs=16` | - | 0.027 ± 0.000 | 0.019 ± 0.001 | 0.037 ± 0.001 | 0.054 ± 0.006 | - | - |
| large | `solve` | f64 | 1 | `64x64,rhs=64` | - | 0.043 ± 0.000 | 0.030 ± 0.000 | 0.054 ± 0.007 | 0.129 ± 0.016 | - | - |
| large | `svd` | f64 | 1 | `64x64` | - | 0.385 ± 0.002 | 0.367 ± 0.001 | 0.363 ± 0.003 | 0.414 ± 0.008 | - | - |
| small | `eigh` | f64 | 1 | `2x2` | - | 0.055 ± 0.000 | 0.003 ± 0.000 | 0.005 ± 0.000 | 0.008 ± 0.001 | - | - |
| small | `eigh` | f64 | 1 | `4x4` | - | 0.052 ± 0.001 | 0.004 ± 0.000 | 0.006 ± 0.000 | 0.010 ± 0.000 | - | - |
| small | `eigh` | f64 | 1 | `8x8` | - | 0.042 ± 0.000 | 0.007 ± 0.000 | 0.009 ± 0.000 | 0.013 ± 0.000 | - | - |
| small | `einsum_ij_jk_ik` | f64 | 1 | `2x2` | - | 0.026 ± 0.000 | 0.005 ± 0.000 | 0.008 ± 0.000 | 0.095 ± 0.002 | - | - |
| small | `einsum_ij_jk_ik` | f64 | 1 | `4x4` | - | 0.013 ± 0.000 | 0.005 ± 0.000 | 0.008 ± 0.000 | 0.097 ± 0.001 | - | - |
| small | `einsum_ij_jk_ik` | f64 | 1 | `8x8` | - | 0.013 ± 0.000 | 0.005 ± 0.000 | 0.009 ± 0.000 | 0.101 ± 0.002 | - | - |
| small | `grad_sum_eigh_jvp` | f64 | 1 | `2x2` | - | 0.356 ± 0.004 | 0.018 ± 0.000 | 0.085 ± 0.002 | 0.008 ± 0.000 | - | - |
| small | `grad_sum_eigh_jvp` | f64 | 1 | `4x4` | - | 0.192 ± 0.002 | 0.020 ± 0.000 | 0.086 ± 0.002 | 0.009 ± 0.000 | - | - |
| small | `grad_sum_eigh_jvp` | f64 | 1 | `8x8` | - | 0.171 ± 0.001 | 0.025 ± 0.001 | 0.091 ± 0.001 | 0.015 ± 0.001 | - | - |
| small | `grad_sum_eigh_vjp` | f64 | 1 | `2x2` | - | 0.349 ± 0.002 | 0.016 ± 0.000 | 0.079 ± 0.001 | 0.008 ± 0.000 | - | - |
| small | `grad_sum_eigh_vjp` | f64 | 1 | `4x4` | - | 0.190 ± 0.001 | 0.019 ± 0.000 | 0.080 ± 0.001 | 0.010 ± 0.000 | - | - |
| small | `grad_sum_eigh_vjp` | f64 | 1 | `8x8` | - | 0.167 ± 0.002 | 0.024 ± 0.000 | 0.083 ± 0.001 | 0.016 ± 0.000 | - | - |
| small | `grad_sum_lu_jvp` | f64 | 1 | `2x2` | - | 1.214 ± 0.007 | 0.021 ± 0.000 | 0.131 ± 0.004 | 0.009 ± 0.001 | - | - |
| small | `grad_sum_lu_jvp` | f64 | 1 | `4x4` | - | 0.557 ± 0.004 | 0.022 ± 0.000 | 0.129 ± 0.001 | 0.009 ± 0.000 | - | - |
| small | `grad_sum_lu_jvp` | f64 | 1 | `8x8` | - | 0.582 ± 0.006 | 0.023 ± 0.000 | 0.131 ± 0.001 | 0.018 ± 0.000 | - | - |
| small | `grad_sum_lu_vjp` | f64 | 1 | `2x2` | - | 1.183 ± 0.009 | 0.020 ± 0.000 | 0.111 ± 0.001 | 0.009 ± 0.000 | - | - |
| small | `grad_sum_lu_vjp` | f64 | 1 | `4x4` | - | 0.521 ± 0.004 | 0.020 ± 0.000 | 0.110 ± 0.002 | 0.010 ± 0.000 | - | - |
| small | `grad_sum_lu_vjp` | f64 | 1 | `8x8` | - | 0.536 ± 0.009 | 0.022 ± 0.000 | 0.111 ± 0.001 | 0.017 ± 0.000 | - | - |
| small | `grad_sum_matmul_backward` | f64 | 1 | `2x2` | - | 0.154 ± 0.005 | 0.006 ± 0.000 | 0.027 ± 0.001 | 0.010 ± 0.001 | - | - |
| small | `grad_sum_matmul_backward` | f64 | 1 | `4x4` | - | 0.067 ± 0.001 | 0.006 ± 0.000 | 0.029 ± 0.001 | 0.010 ± 0.000 | - | - |
| small | `grad_sum_matmul_backward` | f64 | 1 | `8x8` | - | 0.067 ± 0.001 | 0.007 ± 0.000 | 0.028 ± 0.000 | 0.018 ± 0.000 | - | - |
| small | `grad_sum_qr_jvp` | f64 | 1 | `2x2` | - | 1.221 ± 0.007 | 0.027 ± 0.000 | 0.098 ± 0.003 | 0.009 ± 0.000 | - | - |
| small | `grad_sum_qr_jvp` | f64 | 1 | `4x4` | - | 0.587 ± 0.004 | 0.028 ± 0.000 | 0.095 ± 0.002 | 0.009 ± 0.000 | - | - |
| small | `grad_sum_qr_jvp` | f64 | 1 | `8x8` | - | 0.586 ± 0.004 | 0.031 ± 0.000 | 0.098 ± 0.002 | 0.017 ± 0.001 | - | - |
| small | `grad_sum_qr_vjp` | f64 | 1 | `2x2` | - | 1.217 ± 0.009 | 0.028 ± 0.000 | 0.104 ± 0.001 | 0.008 ± 0.000 | - | - |
| small | `grad_sum_qr_vjp` | f64 | 1 | `4x4` | - | 0.562 ± 0.004 | 0.028 ± 0.000 | 0.104 ± 0.001 | 0.009 ± 0.000 | - | - |
| small | `grad_sum_qr_vjp` | f64 | 1 | `8x8` | - | 0.552 ± 0.006 | 0.031 ± 0.001 | 0.105 ± 0.001 | 0.015 ± 0.001 | - | - |
| small | `grad_sum_solve_backward` | f64 | 1 | `2x2,rhs=1` | - | 0.287 ± 0.011 | 0.021 ± 0.000 | 0.042 ± 0.001 | 0.012 ± 0.000 | - | - |
| small | `grad_sum_solve_backward` | f64 | 1 | `4x4,rhs=1` | - | 0.234 ± 0.012 | 0.020 ± 0.000 | 0.045 ± 0.001 | 0.013 ± 0.000 | - | - |
| small | `grad_sum_solve_backward` | f64 | 1 | `8x8,rhs=1` | - | 0.211 ± 0.015 | 0.022 ± 0.000 | 0.045 ± 0.000 | 0.013 ± 0.000 | - | - |
| small | `grad_sum_solve_jvp` | f64 | 1 | `2x2,rhs=1` | - | 0.246 ± 0.001 | 0.015 ± 0.000 | 0.209 ± 0.003 | 0.009 ± 0.000 | - | - |
| small | `grad_sum_solve_jvp` | f64 | 1 | `4x4,rhs=1` | - | 0.222 ± 0.001 | 0.015 ± 0.000 | 0.208 ± 0.001 | 0.009 ± 0.000 | - | - |
| small | `grad_sum_solve_jvp` | f64 | 1 | `8x8,rhs=1` | - | 0.190 ± 0.001 | 0.016 ± 0.000 | 0.209 ± 0.003 | 0.009 ± 0.000 | - | - |
| small | `grad_sum_solve_vjp` | f64 | 1 | `2x2,rhs=1` | - | 0.282 ± 0.001 | 0.014 ± 0.000 | 0.101 ± 0.001 | 0.009 ± 0.000 | - | - |
| small | `grad_sum_solve_vjp` | f64 | 1 | `4x4,rhs=1` | - | 0.238 ± 0.001 | 0.014 ± 0.000 | 0.100 ± 0.014 | 0.010 ± 0.000 | - | - |
| small | `grad_sum_solve_vjp` | f64 | 1 | `8x8,rhs=1` | - | 0.205 ± 0.001 | 0.015 ± 0.000 | 0.101 ± 0.001 | 0.010 ± 0.002 | - | - |
| small | `grad_sum_svd_s_backward` | f64 | 1 | `2x2` | - | 0.271 ± 0.011 | 0.012 ± 0.000 | 0.034 ± 0.000 | 0.010 ± 0.000 | - | - |
| small | `grad_sum_svd_s_backward` | f64 | 1 | `4x4` | - | 0.157 ± 0.010 | 0.015 ± 0.000 | 0.038 ± 0.001 | 0.011 ± 0.000 | - | - |
| small | `grad_sum_svd_s_backward` | f64 | 1 | `8x8` | - | 0.135 ± 0.007 | 0.023 ± 0.000 | 0.045 ± 0.001 | 0.017 ± 0.001 | - | - |
| small | `grad_sum_svd_s_jvp` | f64 | 1 | `2x2` | - | 0.237 ± 0.000 | 0.013 ± 0.000 | 0.121 ± 0.001 | 0.009 ± 0.000 | - | - |
| small | `grad_sum_svd_s_jvp` | f64 | 1 | `4x4` | - | 0.146 ± 0.002 | 0.016 ± 0.000 | 0.126 ± 0.002 | 0.010 ± 0.000 | - | - |
| small | `grad_sum_svd_s_jvp` | f64 | 1 | `8x8` | - | 0.125 ± 0.001 | 0.024 ± 0.000 | 0.135 ± 0.003 | 0.016 ± 0.000 | - | - |
| small | `grad_sum_svd_s_vjp` | f64 | 1 | `2x2` | - | 0.226 ± 0.000 | 0.012 ± 0.000 | 0.085 ± 0.001 | 0.009 ± 0.000 | - | - |
| small | `grad_sum_svd_s_vjp` | f64 | 1 | `4x4` | - | 0.114 ± 0.000 | 0.015 ± 0.000 | 0.087 ± 0.001 | 0.011 ± 0.000 | - | - |
| small | `grad_sum_svd_s_vjp` | f64 | 1 | `8x8` | - | 0.106 ± 0.000 | 0.023 ± 0.000 | 0.095 ± 0.001 | 0.015 ± 0.001 | - | - |
| small | `matmul` | f64 | 1 | `2x2` | - | 0.014 ± 0.000 | 0.002 ± 0.000 | 0.001 ± 0.000 | 0.007 ± 0.000 | - | - |
| small | `matmul` | f64 | 1 | `32x32` | - | 0.003 ± 0.000 | 0.003 ± 0.000 | 0.004 ± 0.000 | 0.012 ± 0.001 | - | - |
| small | `matmul` | f64 | 1 | `4x4` | - | 0.013 ± 0.000 | 0.002 ± 0.000 | 0.002 ± 0.000 | 0.007 ± 0.000 | - | - |
| small | `matmul` | f64 | 1 | `64x64` | - | 0.009 ± 0.001 | 0.008 ± 0.000 | 0.023 ± 0.000 | 0.035 ± 0.002 | - | - |
| small | `matmul` | f64 | 1 | `8x8` | - | 0.008 ± 0.000 | 0.002 ± 0.000 | 0.002 ± 0.000 | 0.010 ± 0.000 | - | - |
| small | `qr` | f64 | 1 | `2x2` | - | 0.055 ± 0.000 | 0.003 ± 0.000 | 0.004 ± 0.001 | 0.008 ± 0.001 | - | - |
| small | `qr` | f64 | 1 | `4x4` | - | 0.027 ± 0.000 | 0.003 ± 0.000 | 0.004 ± 0.000 | 0.009 ± 0.001 | - | - |
| small | `qr` | f64 | 1 | `8x8` | - | 0.028 ± 0.000 | 0.004 ± 0.000 | 0.005 ± 0.000 | 0.010 ± 0.000 | - | - |
| small | `solve` | f64 | 1 | `2x2,rhs=1` | - | 0.030 ± 0.000 | 0.003 ± 0.000 | 0.009 ± 0.000 | 0.008 ± 0.000 | - | - |
| small | `solve` | f64 | 1 | `2x2,rhs=4` | - | 0.016 ± 0.000 | 0.003 ± 0.000 | 0.009 ± 0.000 | 0.008 ± 0.000 | - | - |
| small | `solve` | f64 | 1 | `4x4,rhs=1` | - | 0.052 ± 0.000 | 0.003 ± 0.000 | 0.009 ± 0.000 | 0.009 ± 0.000 | - | - |
| small | `solve` | f64 | 1 | `4x4,rhs=4` | - | 0.016 ± 0.000 | 0.003 ± 0.000 | 0.010 ± 0.000 | 0.009 ± 0.000 | - | - |
| small | `solve` | f64 | 1 | `8x8,rhs=1` | - | 0.026 ± 0.000 | 0.004 ± 0.000 | 0.010 ± 0.000 | 0.009 ± 0.000 | - | - |
| small | `solve` | f64 | 1 | `8x8,rhs=4` | - | 0.026 ± 0.000 | 0.004 ± 0.000 | 0.011 ± 0.000 | 0.009 ± 0.000 | - | - |
| small | `svd` | f64 | 1 | `2x2` | - | 0.082 ± 0.001 | 0.004 ± 0.000 | 0.006 ± 0.000 | 0.010 ± 0.001 | - | - |
| small | `svd` | f64 | 1 | `4x4` | - | 0.065 ± 0.001 | 0.006 ± 0.000 | 0.009 ± 0.000 | 0.012 ± 0.000 | - | - |
| small | `svd` | f64 | 1 | `8x8` | - | 0.056 ± 0.000 | 0.010 ± 0.000 | 0.014 ± 0.000 | 0.017 ± 0.001 | - | - |

### Cross-Backend Spread Audit

Rows with a successful cell more than 10x faster than the slowest successful cell are flagged for operation-specific review. This cross-backend spread check is a warning, not a correctness verdict.

- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=1, shape=`2x2xbatch16 (native batch layout)`): `pytorch-cpu` is 10.8x faster than the slowest successful cell (`jax-cpu`, 0.098 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=1, shape=`2x2xbatch16 (native batch layout)`): `tenferro-eager` is 76.1x faster than the slowest successful cell (`jax-cpu`, 0.098 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=1, shape=`2x2xbatch16 (native batch layout)`): `tenferro-trace` is 51.5x faster than the slowest successful cell (`jax-cpu`, 0.098 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=1, shape=`2x2xbatch64 (native batch layout)`): `tenferro-eager` is 70.0x faster than the slowest successful cell (`jax-cpu`, 0.104 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=1, shape=`2x2xbatch64 (native batch layout)`): `tenferro-trace` is 50.6x faster than the slowest successful cell (`jax-cpu`, 0.104 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=1, shape=`4x4xbatch16 (native batch layout)`): `tenferro-eager` is 65.4x faster than the slowest successful cell (`jax-cpu`, 0.105 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=1, shape=`4x4xbatch16 (native batch layout)`): `tenferro-trace` is 47.6x faster than the slowest successful cell (`jax-cpu`, 0.105 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=1, shape=`4x4xbatch64 (native batch layout)`): `tenferro-eager` is 45.6x faster than the slowest successful cell (`jax-cpu`, 0.106 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=1, shape=`4x4xbatch64 (native batch layout)`): `tenferro-trace` is 36.8x faster than the slowest successful cell (`jax-cpu`, 0.106 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/grad_sum_batched_matmul_backward` (f64, threads=1, shape=`2x2xbatch16 (native batch layout)`): `tenferro-trace` is 10.0x faster than the slowest successful cell (`pytorch-cpu`, 0.063 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/grad_sum_batched_matmul_backward` (f64, threads=1, shape=`2x2xbatch64 (native batch layout)`): `tenferro-trace` is 10.3x faster than the slowest successful cell (`pytorch-cpu`, 0.068 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/eigh` (f64, threads=1, shape=`2x2`): `pytorch-cpu` is 11.4x faster than the slowest successful cell (`tenferro-eager`, 0.055 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/eigh` (f64, threads=1, shape=`2x2`): `tenferro-trace` is 18.6x faster than the slowest successful cell (`tenferro-eager`, 0.055 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/eigh` (f64, threads=1, shape=`4x4`): `tenferro-trace` is 13.2x faster than the slowest successful cell (`tenferro-eager`, 0.052 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/einsum_ij_jk_ik` (f64, threads=1, shape=`2x2`): `pytorch-cpu` is 11.8x faster than the slowest successful cell (`jax-cpu`, 0.095 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/einsum_ij_jk_ik` (f64, threads=1, shape=`2x2`): `tenferro-trace` is 19.5x faster than the slowest successful cell (`jax-cpu`, 0.095 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/einsum_ij_jk_ik` (f64, threads=1, shape=`4x4`): `pytorch-cpu` is 11.5x faster than the slowest successful cell (`jax-cpu`, 0.097 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/einsum_ij_jk_ik` (f64, threads=1, shape=`4x4`): `tenferro-trace` is 19.6x faster than the slowest successful cell (`jax-cpu`, 0.097 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/einsum_ij_jk_ik` (f64, threads=1, shape=`8x8`): `pytorch-cpu` is 11.5x faster than the slowest successful cell (`jax-cpu`, 0.101 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/einsum_ij_jk_ik` (f64, threads=1, shape=`8x8`): `tenferro-trace` is 20.1x faster than the slowest successful cell (`jax-cpu`, 0.101 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_eigh_jvp` (f64, threads=1, shape=`2x2`): `jax-cpu` is 46.3x faster than the slowest successful cell (`tenferro-eager`, 0.356 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_eigh_jvp` (f64, threads=1, shape=`2x2`): `tenferro-trace` is 20.2x faster than the slowest successful cell (`tenferro-eager`, 0.356 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_eigh_jvp` (f64, threads=1, shape=`4x4`): `jax-cpu` is 21.5x faster than the slowest successful cell (`tenferro-eager`, 0.192 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_eigh_jvp` (f64, threads=1, shape=`8x8`): `jax-cpu` is 11.4x faster than the slowest successful cell (`tenferro-eager`, 0.171 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_eigh_vjp` (f64, threads=1, shape=`2x2`): `jax-cpu` is 44.2x faster than the slowest successful cell (`tenferro-eager`, 0.349 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_eigh_vjp` (f64, threads=1, shape=`2x2`): `tenferro-trace` is 21.3x faster than the slowest successful cell (`tenferro-eager`, 0.349 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_eigh_vjp` (f64, threads=1, shape=`4x4`): `jax-cpu` is 19.6x faster than the slowest successful cell (`tenferro-eager`, 0.190 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_eigh_vjp` (f64, threads=1, shape=`4x4`): `tenferro-trace` is 10.3x faster than the slowest successful cell (`tenferro-eager`, 0.190 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_eigh_vjp` (f64, threads=1, shape=`8x8`): `jax-cpu` is 10.4x faster than the slowest successful cell (`tenferro-eager`, 0.167 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_lu_jvp` (f64, threads=1, shape=`2x2`): `jax-cpu` is 131.8x faster than the slowest successful cell (`tenferro-eager`, 1.214 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_lu_jvp` (f64, threads=1, shape=`2x2`): `tenferro-trace` is 56.7x faster than the slowest successful cell (`tenferro-eager`, 1.214 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_lu_jvp` (f64, threads=1, shape=`4x4`): `jax-cpu` is 60.9x faster than the slowest successful cell (`tenferro-eager`, 0.557 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_lu_jvp` (f64, threads=1, shape=`4x4`): `tenferro-trace` is 25.8x faster than the slowest successful cell (`tenferro-eager`, 0.557 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_lu_jvp` (f64, threads=1, shape=`8x8`): `jax-cpu` is 32.2x faster than the slowest successful cell (`tenferro-eager`, 0.582 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_lu_jvp` (f64, threads=1, shape=`8x8`): `tenferro-trace` is 24.9x faster than the slowest successful cell (`tenferro-eager`, 0.582 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_lu_vjp` (f64, threads=1, shape=`2x2`): `jax-cpu` is 136.3x faster than the slowest successful cell (`tenferro-eager`, 1.183 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_lu_vjp` (f64, threads=1, shape=`2x2`): `pytorch-cpu` is 10.7x faster than the slowest successful cell (`tenferro-eager`, 1.183 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_lu_vjp` (f64, threads=1, shape=`2x2`): `tenferro-trace` is 59.6x faster than the slowest successful cell (`tenferro-eager`, 1.183 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_lu_vjp` (f64, threads=1, shape=`4x4`): `jax-cpu` is 53.9x faster than the slowest successful cell (`tenferro-eager`, 0.521 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_lu_vjp` (f64, threads=1, shape=`4x4`): `tenferro-trace` is 25.7x faster than the slowest successful cell (`tenferro-eager`, 0.521 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_lu_vjp` (f64, threads=1, shape=`8x8`): `jax-cpu` is 30.7x faster than the slowest successful cell (`tenferro-eager`, 0.536 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_lu_vjp` (f64, threads=1, shape=`8x8`): `tenferro-trace` is 24.2x faster than the slowest successful cell (`tenferro-eager`, 0.536 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_matmul_backward` (f64, threads=1, shape=`2x2`): `jax-cpu` is 14.8x faster than the slowest successful cell (`tenferro-eager`, 0.154 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_matmul_backward` (f64, threads=1, shape=`2x2`): `tenferro-trace` is 26.0x faster than the slowest successful cell (`tenferro-eager`, 0.154 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_matmul_backward` (f64, threads=1, shape=`4x4`): `tenferro-trace` is 11.0x faster than the slowest successful cell (`tenferro-eager`, 0.067 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_matmul_backward` (f64, threads=1, shape=`8x8`): `tenferro-trace` is 10.3x faster than the slowest successful cell (`tenferro-eager`, 0.067 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_qr_jvp` (f64, threads=1, shape=`2x2`): `jax-cpu` is 142.0x faster than the slowest successful cell (`tenferro-eager`, 1.221 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_qr_jvp` (f64, threads=1, shape=`2x2`): `pytorch-cpu` is 12.5x faster than the slowest successful cell (`tenferro-eager`, 1.221 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_qr_jvp` (f64, threads=1, shape=`2x2`): `tenferro-trace` is 44.7x faster than the slowest successful cell (`tenferro-eager`, 1.221 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_qr_jvp` (f64, threads=1, shape=`4x4`): `jax-cpu` is 64.5x faster than the slowest successful cell (`tenferro-eager`, 0.587 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_qr_jvp` (f64, threads=1, shape=`4x4`): `tenferro-trace` is 20.9x faster than the slowest successful cell (`tenferro-eager`, 0.587 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_qr_jvp` (f64, threads=1, shape=`8x8`): `jax-cpu` is 34.4x faster than the slowest successful cell (`tenferro-eager`, 0.586 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_qr_jvp` (f64, threads=1, shape=`8x8`): `tenferro-trace` is 19.2x faster than the slowest successful cell (`tenferro-eager`, 0.586 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_qr_vjp` (f64, threads=1, shape=`2x2`): `jax-cpu` is 148.0x faster than the slowest successful cell (`tenferro-eager`, 1.217 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_qr_vjp` (f64, threads=1, shape=`2x2`): `pytorch-cpu` is 11.7x faster than the slowest successful cell (`tenferro-eager`, 1.217 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_qr_vjp` (f64, threads=1, shape=`2x2`): `tenferro-trace` is 44.0x faster than the slowest successful cell (`tenferro-eager`, 1.217 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_qr_vjp` (f64, threads=1, shape=`4x4`): `jax-cpu` is 60.8x faster than the slowest successful cell (`tenferro-eager`, 0.562 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_qr_vjp` (f64, threads=1, shape=`4x4`): `tenferro-trace` is 19.8x faster than the slowest successful cell (`tenferro-eager`, 0.562 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_qr_vjp` (f64, threads=1, shape=`8x8`): `jax-cpu` is 36.8x faster than the slowest successful cell (`tenferro-eager`, 0.552 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_qr_vjp` (f64, threads=1, shape=`8x8`): `tenferro-trace` is 17.7x faster than the slowest successful cell (`tenferro-eager`, 0.552 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_solve_backward` (f64, threads=1, shape=`2x2,rhs=1`): `jax-cpu` is 23.6x faster than the slowest successful cell (`tenferro-eager`, 0.287 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_solve_backward` (f64, threads=1, shape=`2x2,rhs=1`): `tenferro-trace` is 13.8x faster than the slowest successful cell (`tenferro-eager`, 0.287 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_solve_backward` (f64, threads=1, shape=`4x4,rhs=1`): `jax-cpu` is 18.1x faster than the slowest successful cell (`tenferro-eager`, 0.234 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_solve_backward` (f64, threads=1, shape=`4x4,rhs=1`): `tenferro-trace` is 11.4x faster than the slowest successful cell (`tenferro-eager`, 0.234 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_solve_backward` (f64, threads=1, shape=`8x8,rhs=1`): `jax-cpu` is 16.2x faster than the slowest successful cell (`tenferro-eager`, 0.211 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_solve_jvp` (f64, threads=1, shape=`2x2,rhs=1`): `jax-cpu` is 28.2x faster than the slowest successful cell (`tenferro-eager`, 0.246 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_solve_jvp` (f64, threads=1, shape=`2x2,rhs=1`): `tenferro-trace` is 16.5x faster than the slowest successful cell (`tenferro-eager`, 0.246 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_solve_jvp` (f64, threads=1, shape=`4x4,rhs=1`): `jax-cpu` is 25.0x faster than the slowest successful cell (`tenferro-eager`, 0.222 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_solve_jvp` (f64, threads=1, shape=`4x4,rhs=1`): `tenferro-trace` is 14.8x faster than the slowest successful cell (`tenferro-eager`, 0.222 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_solve_jvp` (f64, threads=1, shape=`8x8,rhs=1`): `jax-cpu` is 22.4x faster than the slowest successful cell (`pytorch-cpu`, 0.209 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_solve_jvp` (f64, threads=1, shape=`8x8,rhs=1`): `tenferro-trace` is 13.0x faster than the slowest successful cell (`pytorch-cpu`, 0.209 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_solve_vjp` (f64, threads=1, shape=`2x2,rhs=1`): `jax-cpu` is 30.3x faster than the slowest successful cell (`tenferro-eager`, 0.282 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_solve_vjp` (f64, threads=1, shape=`2x2,rhs=1`): `tenferro-trace` is 19.5x faster than the slowest successful cell (`tenferro-eager`, 0.282 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_solve_vjp` (f64, threads=1, shape=`4x4,rhs=1`): `jax-cpu` is 24.9x faster than the slowest successful cell (`tenferro-eager`, 0.238 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_solve_vjp` (f64, threads=1, shape=`4x4,rhs=1`): `tenferro-trace` is 16.7x faster than the slowest successful cell (`tenferro-eager`, 0.238 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_solve_vjp` (f64, threads=1, shape=`8x8,rhs=1`): `jax-cpu` is 20.0x faster than the slowest successful cell (`tenferro-eager`, 0.205 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_solve_vjp` (f64, threads=1, shape=`8x8,rhs=1`): `tenferro-trace` is 13.3x faster than the slowest successful cell (`tenferro-eager`, 0.205 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_svd_s_backward` (f64, threads=1, shape=`2x2`): `jax-cpu` is 27.8x faster than the slowest successful cell (`tenferro-eager`, 0.271 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_svd_s_backward` (f64, threads=1, shape=`2x2`): `tenferro-trace` is 23.4x faster than the slowest successful cell (`tenferro-eager`, 0.271 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_svd_s_backward` (f64, threads=1, shape=`4x4`): `jax-cpu` is 14.2x faster than the slowest successful cell (`tenferro-eager`, 0.157 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_svd_s_backward` (f64, threads=1, shape=`4x4`): `tenferro-trace` is 10.6x faster than the slowest successful cell (`tenferro-eager`, 0.157 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_svd_s_jvp` (f64, threads=1, shape=`2x2`): `jax-cpu` is 27.6x faster than the slowest successful cell (`tenferro-eager`, 0.237 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_svd_s_jvp` (f64, threads=1, shape=`2x2`): `tenferro-trace` is 18.2x faster than the slowest successful cell (`tenferro-eager`, 0.237 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_svd_s_jvp` (f64, threads=1, shape=`4x4`): `jax-cpu` is 14.0x faster than the slowest successful cell (`tenferro-eager`, 0.146 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_svd_s_vjp` (f64, threads=1, shape=`2x2`): `jax-cpu` is 24.9x faster than the slowest successful cell (`tenferro-eager`, 0.226 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_svd_s_vjp` (f64, threads=1, shape=`2x2`): `tenferro-trace` is 19.3x faster than the slowest successful cell (`tenferro-eager`, 0.226 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_svd_s_vjp` (f64, threads=1, shape=`4x4`): `jax-cpu` is 10.6x faster than the slowest successful cell (`tenferro-eager`, 0.114 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/matmul` (f64, threads=1, shape=`2x2`): `pytorch-cpu` is 10.3x faster than the slowest successful cell (`tenferro-eager`, 0.014 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/qr` (f64, threads=1, shape=`2x2`): `pytorch-cpu` is 15.2x faster than the slowest successful cell (`tenferro-eager`, 0.055 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/qr` (f64, threads=1, shape=`2x2`): `tenferro-trace` is 19.4x faster than the slowest successful cell (`tenferro-eager`, 0.055 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/solve` (f64, threads=1, shape=`4x4,rhs=1`): `tenferro-trace` is 15.0x faster than the slowest successful cell (`tenferro-eager`, 0.052 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/svd` (f64, threads=1, shape=`2x2`): `pytorch-cpu` is 12.8x faster than the slowest successful cell (`tenferro-eager`, 0.082 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/svd` (f64, threads=1, shape=`2x2`): `tenferro-trace` is 19.7x faster than the slowest successful cell (`tenferro-eager`, 0.082 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/svd` (f64, threads=1, shape=`4x4`): `tenferro-trace` is 11.6x faster than the slowest successful cell (`tenferro-eager`, 0.065 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.

### Physical Bound Audit

This independent check derives minimum logical bytes from dtype and shape for materializing public API operations, plus conservative operation FLOPs for reductions, Frobenius norms, matrix products, triangular solves, and recognized dense linalg families. Decorated shapes (`->`, `rhs=`, and `+`) are parsed explicitly. Operations whose touched region cannot be inferred conservatively from the reported shape are left unmodeled. It assumes at most 100 GB/s and 50 GFLOP/s per requested CPU thread, capped at 1000 GB/s and 3200 GFLOP/s. A cell more than 10x faster than the resulting lower bound is flagged. These deliberately generous ceilings are a sanity screen, not a performance gate.

No cell exceeded the conservative physical bound by more than 10x.

## Threads: 4

Source report: `data/results/amd-cpu/cpu/einsum/20261230_182310/cpu_ops_report.md`.


- Suite: `cpu/cpu_ops`
- Target profile: `amd-cpu`
- Suite file: `benchmarks/cpu/einsum.yaml`
- Run metadata: `data/results/amd-cpu/cpu/einsum/20261230_182310/run.yaml`
- Timestamp: `2026-12-30T18:23:10.684608+00:00`

Latest run: `./scripts/run_all.sh 4`.

This file is generated from one CPU ops run under `data/results/amd-cpu/cpu/einsum/20261230_182310`.

- tenferro-rs commit: `99666418ed3522d8b4369101ccf3826fdb006a39`

### CPU Information

- Model: `Intel(R) Xeon(R) 6975P-C`
- Vendor: `GenuineIntel`
- Logical CPUs: `4`
- Sockets: `1`
- Cores per socket: `2`
- Threads per core: `2`
- NUMA nodes: `1`
- Transparent huge pages: `madvise (always [madvise] never)`
- Transparent huge page defrag: `madvise (always defer defer+madvise [madvise] never)`
- Python platform: `Linux-7.0.0-1021-aws-x86_64-with-glibc2.39`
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


- CSV: `data/results/amd-cpu/cpu/einsum/20261230_182310/cpu_ops_t4_20261230_182310.csv`

### CPU Benchmark Items

Small rows use time/memory-bounded batches, normalized per operation. Tenferro eager/trace share a CPU execution scope outside timing. Eager primal and backward rows reuse a borrowed session entered before sampling. A backward row times the forward pass plus `EagerTensor::backward` run through that session's engine, one operation per sample; its gradients are checked against scalar references before timing, and accumulated gradients are cleared after every sample, outside timing. Raw JSONL records contain batch durations and operation counts.

Median ± IQR (ms). Missing backends are shown as `-`.

| suite | benchmark | dtype | threads | shape | tenferro-rs direct API (ms) | tenferro-rs eager mode (ms) | tenferro-rs trace mode (ms) | PyTorch Python (ms) | JAX Python (XLA CPU) (ms) | Julia (Base/LinearAlgebra) (ms) | Julia (Strided.jl) (ms) |
|---|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|
| batched | `batched_eigh` | f64 | 4 | `2x2xbatch16 (native batch layout)` | - | 0.009 ± 0.000 | 0.009 ± 0.000 | 0.011 ± 0.000 | 0.012 ± 0.001 | - | - |
| batched | `batched_eigh` | f64 | 4 | `2x2xbatch64 (native batch layout)` | - | 0.026 ± 0.000 | 0.025 ± 0.000 | 0.027 ± 0.000 | 0.030 ± 0.005 | - | - |
| batched | `batched_eigh` | f64 | 4 | `4x4xbatch16 (native batch layout)` | - | 0.025 ± 0.000 | 0.024 ± 0.000 | 0.028 ± 0.001 | 0.029 ± 0.000 | - | - |
| batched | `batched_eigh` | f64 | 4 | `4x4xbatch64 (native batch layout)` | - | 0.090 ± 0.001 | 0.090 ± 0.001 | 0.091 ± 0.000 | 0.104 ± 0.003 | - | - |
| batched | `batched_matmul_ikb_kjb_ijb` | f64 | 4 | `2x2xbatch16 (native batch layout)` | - | 0.002 ± 0.000 | 0.002 ± 0.000 | 0.009 ± 0.000 | 0.096 ± 0.001 | - | - |
| batched | `batched_matmul_ikb_kjb_ijb` | f64 | 4 | `2x2xbatch64 (native batch layout)` | - | 0.002 ± 0.000 | 0.002 ± 0.000 | 0.011 ± 0.000 | 0.107 ± 0.000 | - | - |
| batched | `batched_matmul_ikb_kjb_ijb` | f64 | 4 | `4x4xbatch1024 (native batch layout)` | - | 0.016 ± 0.001 | 0.016 ± 0.001 | 0.088 ± 0.004 | 0.205 ± 0.012 | - | - |
| batched | `batched_matmul_ikb_kjb_ijb` | f64 | 4 | `4x4xbatch16 (native batch layout)` | - | 0.002 ± 0.000 | 0.002 ± 0.000 | 0.011 ± 0.000 | 0.109 ± 0.001 | - | - |
| batched | `batched_matmul_ikb_kjb_ijb` | f64 | 4 | `4x4xbatch64 (native batch layout)` | - | 0.002 ± 0.000 | 0.003 ± 0.000 | 0.017 ± 0.000 | 0.114 ± 0.001 | - | - |
| batched | `batched_qr` | f64 | 4 | `2x2xbatch16 (native batch layout)` | - | 0.007 ± 0.000 | 0.006 ± 0.000 | 0.011 ± 0.000 | 0.011 ± 0.000 | - | - |
| batched | `batched_qr` | f64 | 4 | `2x2xbatch64 (native batch layout)` | - | 0.016 ± 0.000 | 0.016 ± 0.000 | 0.022 ± 0.001 | 0.020 ± 0.000 | - | - |
| batched | `batched_qr` | f64 | 4 | `4x4xbatch16 (native batch layout)` | - | 0.011 ± 0.000 | 0.010 ± 0.000 | 0.019 ± 0.000 | 0.017 ± 0.001 | - | - |
| batched | `batched_qr` | f64 | 4 | `4x4xbatch64 (native batch layout)` | - | 0.033 ± 0.000 | 0.032 ± 0.000 | 0.052 ± 0.001 | 0.055 ± 0.001 | - | - |
| batched | `batched_solve` | f64 | 4 | `2x2xbatch16 (native batch layout),rhs=1` | - | 0.006 ± 0.000 | 0.005 ± 0.000 | 0.017 ± 0.000 | 0.011 ± 0.000 | - | - |
| batched | `batched_solve` | f64 | 4 | `2x2xbatch64 (native batch layout),rhs=1` | - | 0.012 ± 0.000 | 0.010 ± 0.000 | 0.023 ± 0.000 | 0.022 ± 0.001 | - | - |
| batched | `batched_solve` | f64 | 4 | `4x4xbatch16 (native batch layout),rhs=1` | - | 0.007 ± 0.000 | 0.006 ± 0.000 | 0.019 ± 0.001 | 0.013 ± 0.000 | - | - |
| batched | `batched_solve` | f64 | 4 | `4x4xbatch64 (native batch layout),rhs=1` | - | 0.016 ± 0.000 | 0.014 ± 0.000 | 0.026 ± 0.000 | 0.027 ± 0.001 | - | - |
| batched | `batched_svd` | f64 | 4 | `2x2xbatch16 (native batch layout)` | - | 0.014 ± 0.000 | 0.014 ± 0.000 | 0.018 ± 0.000 | 0.022 ± 0.000 | - | - |
| batched | `batched_svd` | f64 | 4 | `2x2xbatch64 (native batch layout)` | - | 0.044 ± 0.001 | 0.044 ± 0.000 | 0.054 ± 0.001 | 0.062 ± 0.001 | - | - |
| batched | `batched_svd` | f64 | 4 | `4x4xbatch16 (native batch layout)` | - | 0.036 ± 0.000 | 0.036 ± 0.000 | 0.052 ± 0.000 | 0.051 ± 0.001 | - | - |
| batched | `batched_svd` | f64 | 4 | `4x4xbatch64 (native batch layout)` | - | 0.134 ± 0.000 | 0.134 ± 0.001 | 0.185 ± 0.003 | 0.174 ± 0.005 | - | - |
| batched | `grad_sum_batched_matmul_backward` | f64 | 4 | `2x2xbatch16 (native batch layout)` | - | 0.015 ± 0.000 | 0.006 ± 0.000 | 0.064 ± 0.001 | 0.009 ± 0.000 | - | - |
| batched | `grad_sum_batched_matmul_backward` | f64 | 4 | `2x2xbatch64 (native batch layout)` | - | 0.015 ± 0.000 | 0.007 ± 0.000 | 0.068 ± 0.000 | 0.013 ± 0.000 | - | - |
| batched | `grad_sum_batched_matmul_backward` | f64 | 4 | `4x4xbatch16 (native batch layout)` | - | 0.015 ± 0.000 | 0.007 ± 0.000 | 0.069 ± 0.001 | 0.018 ± 0.001 | - | - |
| batched | `grad_sum_batched_matmul_backward` | f64 | 4 | `4x4xbatch64 (native batch layout)` | - | 0.019 ± 0.000 | 0.009 ± 0.000 | 0.088 ± 0.001 | 0.049 ± 0.008 | - | - |
| batched | `grad_sum_batched_solve_backward` | f64 | 4 | `2x2xbatch16 (native batch layout),rhs=1` | - | 0.026 ± 0.000 | 0.030 ± 0.000 | 0.065 ± 0.001 | 0.019 ± 0.000 | - | - |
| batched | `grad_sum_batched_solve_backward` | f64 | 4 | `2x2xbatch64 (native batch layout),rhs=1` | - | 0.037 ± 0.001 | 0.053 ± 0.000 | 0.074 ± 0.001 | 0.046 ± 0.005 | - | - |
| batched | `grad_sum_batched_solve_backward` | f64 | 4 | `4x4xbatch16 (native batch layout),rhs=1` | - | 0.028 ± 0.001 | 0.034 ± 0.000 | 0.068 ± 0.001 | 0.022 ± 0.001 | - | - |
| batched | `grad_sum_batched_solve_backward` | f64 | 4 | `4x4xbatch64 (native batch layout),rhs=1` | - | 0.042 ± 0.001 | 0.066 ± 0.001 | 0.085 ± 0.004 | 0.057 ± 0.006 | - | - |
| large | `eigh` | f64 | 4 | `64x64` | - | 0.189 ± 0.002 | 0.176 ± 0.001 | 0.185 ± 0.002 | 0.276 ± 0.003 | - | - |
| large | `grad_sum_eigh_jvp` | f64 | 4 | `256x256` | - | 3.928 ± 0.041 | 5.995 ± 0.075 | 4.022 ± 0.159 | 7.988 ± 0.724 | - | - |
| large | `grad_sum_eigh_jvp` | f64 | 4 | `512x512` | - | 13.677 ± 0.242 | 23.134 ± 0.292 | 21.196 ± 0.360 | 37.165 ± 4.724 | - | - |
| large | `grad_sum_eigh_vjp` | f64 | 4 | `256x256` | - | 3.890 ± 0.050 | 6.007 ± 0.068 | 3.478 ± 0.099 | 7.442 ± 0.069 | - | - |
| large | `grad_sum_eigh_vjp` | f64 | 4 | `512x512` | - | 13.586 ± 0.207 | 23.140 ± 0.112 | 14.680 ± 0.449 | 38.062 ± 2.465 | - | - |
| large | `grad_sum_lu_jvp` | f64 | 4 | `256x256` | - | 4.089 ± 0.074 | 2.707 ± 0.022 | 3.044 ± 0.100 | 4.656 ± 0.253 | - | - |
| large | `grad_sum_lu_jvp` | f64 | 4 | `512x512` | - | 22.227 ± 0.141 | 13.653 ± 0.112 | 21.050 ± 0.361 | 27.952 ± 5.079 | - | - |
| large | `grad_sum_lu_vjp` | f64 | 4 | `256x256` | - | 3.945 ± 0.015 | 2.695 ± 0.038 | 2.236 ± 0.046 | 4.594 ± 0.510 | - | - |
| large | `grad_sum_lu_vjp` | f64 | 4 | `512x512` | - | 22.579 ± 0.319 | 14.754 ± 0.116 | 11.535 ± 0.551 | 29.026 ± 1.113 | - | - |
| large | `grad_sum_matmul` | f64 | 4 | `64x64` | - | 0.016 ± 0.001 | 0.014 ± 0.000 | 0.021 ± 0.001 | 0.036 ± 0.003 | - | - |
| large | `grad_sum_matmul_backward` | f64 | 4 | `64x64` | - | 0.055 ± 0.008 | 0.039 ± 0.000 | 0.073 ± 0.002 | 0.076 ± 0.001 | - | - |
| large | `grad_sum_qr_jvp` | f64 | 4 | `256x256` | - | 4.511 ± 0.024 | 3.533 ± 0.072 | 2.656 ± 0.018 | 7.959 ± 2.879 | - | - |
| large | `grad_sum_qr_jvp` | f64 | 4 | `512x512` | - | 29.534 ± 0.239 | 19.218 ± 0.115 | 13.658 ± 0.186 | 40.933 ± 9.426 | - | - |
| large | `grad_sum_qr_vjp` | f64 | 4 | `256x256` | - | 4.439 ± 0.046 | 3.467 ± 0.077 | 2.576 ± 0.022 | 7.987 ± 2.738 | - | - |
| large | `grad_sum_qr_vjp` | f64 | 4 | `512x512` | - | 29.651 ± 0.370 | 18.928 ± 0.247 | 12.903 ± 0.200 | 42.713 ± 9.915 | - | - |
| large | `grad_sum_solve_backward` | f64 | 4 | `64x64,rhs=1` | - | 0.191 ± 0.003 | 0.110 ± 0.001 | 0.082 ± 0.001 | 0.056 ± 0.006 | - | - |
| large | `grad_sum_solve_jvp` | f64 | 4 | `256x256,rhs=1` | - | 0.512 ± 0.005 | 0.843 ± 0.007 | 2.579 ± 1.847 | 0.710 ± 0.163 | - | - |
| large | `grad_sum_solve_jvp` | f64 | 4 | `512x512,rhs=1` | - | 1.818 ± 0.025 | 3.346 ± 0.048 | 1.951 ± 0.066 | 2.945 ± 0.132 | - | - |
| large | `grad_sum_solve_vjp` | f64 | 4 | `256x256,rhs=1` | - | 0.524 ± 0.014 | 0.833 ± 0.042 | 2.907 ± 2.557 | 0.739 ± 0.133 | - | - |
| large | `grad_sum_solve_vjp` | f64 | 4 | `512x512,rhs=1` | - | 1.813 ± 0.033 | 3.368 ± 0.036 | 2.794 ± 0.103 | 2.699 ± 0.083 | - | - |
| large | `grad_sum_svd_s_backward` | f64 | 4 | `64x64` | - | 0.520 ± 0.030 | 0.655 ± 0.003 | 0.494 ± 0.009 | 0.592 ± 0.023 | - | - |
| large | `grad_sum_svd_s_jvp` | f64 | 4 | `256x256` | - | 9.039 ± 0.021 | 13.414 ± 0.103 | 8.050 ± 0.159 | 11.238 ± 1.866 | - | - |
| large | `grad_sum_svd_s_jvp` | f64 | 4 | `512x512` | - | 43.096 ± 0.208 | 66.439 ± 2.166 | 44.749 ± 0.788 | 73.947 ± 3.343 | - | - |
| large | `grad_sum_svd_s_vjp` | f64 | 4 | `256x256` | - | 9.048 ± 0.255 | 13.411 ± 0.242 | 6.880 ± 0.092 | 12.009 ± 0.570 | - | - |
| large | `grad_sum_svd_s_vjp` | f64 | 4 | `512x512` | - | 41.627 ± 0.365 | 65.495 ± 0.487 | 33.531 ± 0.243 | 74.774 ± 3.555 | - | - |
| large | `matmul` | f64 | 4 | `128x128` | - | 0.038 ± 0.000 | 0.035 ± 0.001 | 0.066 ± 0.003 | 0.131 ± 0.009 | - | - |
| large | `matmul` | f64 | 4 | `256x256` | - | 0.204 ± 0.005 | 0.196 ± 0.004 | 0.287 ± 0.008 | 0.630 ± 0.057 | - | - |
| large | `matmul_rect` | f64 | 4 | `256x1024 * 1024x256` | - | 0.763 ± 0.022 | 0.771 ± 0.027 | 0.937 ± 0.058 | 2.551 ± 0.224 | - | - |
| large | `qr` | f64 | 4 | `64x64` | - | 0.054 ± 0.001 | 0.052 ± 0.001 | 0.077 ± 0.001 | 0.090 ± 0.004 | - | - |
| large | `solve` | f64 | 4 | `64x64,rhs=1` | - | 0.045 ± 0.001 | 0.029 ± 0.000 | 0.034 ± 0.001 | 0.046 ± 0.001 | - | - |
| large | `solve` | f64 | 4 | `64x64,rhs=16` | - | 0.041 ± 0.003 | 0.032 ± 0.001 | 0.051 ± 0.006 | 0.097 ± 0.005 | - | - |
| large | `solve` | f64 | 4 | `64x64,rhs=64` | - | 0.073 ± 0.001 | 0.058 ± 0.004 | 0.072 ± 0.010 | 0.141 ± 0.008 | - | - |
| large | `svd` | f64 | 4 | `64x64` | - | 0.382 ± 0.002 | 0.382 ± 0.006 | 0.409 ± 0.008 | 0.539 ± 0.034 | - | - |
| small | `eigh` | f64 | 4 | `2x2` | - | 0.054 ± 0.000 | 0.003 ± 0.000 | 0.005 ± 0.000 | 0.008 ± 0.000 | - | - |
| small | `eigh` | f64 | 4 | `4x4` | - | 0.051 ± 0.001 | 0.004 ± 0.000 | 0.006 ± 0.000 | 0.009 ± 0.000 | - | - |
| small | `eigh` | f64 | 4 | `8x8` | - | 0.042 ± 0.000 | 0.007 ± 0.000 | 0.009 ± 0.000 | 0.012 ± 0.000 | - | - |
| small | `einsum_ij_jk_ik` | f64 | 4 | `2x2` | - | 0.026 ± 0.000 | 0.005 ± 0.000 | 0.008 ± 0.000 | 0.096 ± 0.002 | - | - |
| small | `einsum_ij_jk_ik` | f64 | 4 | `4x4` | - | 0.013 ± 0.000 | 0.005 ± 0.000 | 0.008 ± 0.000 | 0.095 ± 0.003 | - | - |
| small | `einsum_ij_jk_ik` | f64 | 4 | `8x8` | - | 0.013 ± 0.000 | 0.005 ± 0.000 | 0.009 ± 0.000 | 0.109 ± 0.001 | - | - |
| small | `grad_sum_eigh_jvp` | f64 | 4 | `2x2` | - | 0.355 ± 0.004 | 0.018 ± 0.000 | 0.086 ± 0.001 | 0.008 ± 0.000 | - | - |
| small | `grad_sum_eigh_jvp` | f64 | 4 | `4x4` | - | 0.191 ± 0.002 | 0.020 ± 0.000 | 0.087 ± 0.001 | 0.009 ± 0.000 | - | - |
| small | `grad_sum_eigh_jvp` | f64 | 4 | `8x8` | - | 0.169 ± 0.001 | 0.025 ± 0.001 | 0.090 ± 0.001 | 0.014 ± 0.001 | - | - |
| small | `grad_sum_eigh_vjp` | f64 | 4 | `2x2` | - | 0.350 ± 0.001 | 0.017 ± 0.000 | 0.078 ± 0.001 | 0.008 ± 0.000 | - | - |
| small | `grad_sum_eigh_vjp` | f64 | 4 | `4x4` | - | 0.189 ± 0.002 | 0.019 ± 0.000 | 0.079 ± 0.001 | 0.010 ± 0.000 | - | - |
| small | `grad_sum_eigh_vjp` | f64 | 4 | `8x8` | - | 0.167 ± 0.010 | 0.024 ± 0.000 | 0.082 ± 0.001 | 0.015 ± 0.000 | - | - |
| small | `grad_sum_lu_jvp` | f64 | 4 | `2x2` | - | 1.210 ± 0.004 | 0.022 ± 0.000 | 0.168 ± 0.004 | 0.009 ± 0.000 | - | - |
| small | `grad_sum_lu_jvp` | f64 | 4 | `4x4` | - | 0.554 ± 0.002 | 0.023 ± 0.000 | 0.167 ± 0.003 | 0.009 ± 0.000 | - | - |
| small | `grad_sum_lu_jvp` | f64 | 4 | `8x8` | - | 0.575 ± 0.002 | 0.024 ± 0.000 | 0.167 ± 0.005 | 0.016 ± 0.001 | - | - |
| small | `grad_sum_lu_vjp` | f64 | 4 | `2x2` | - | 1.176 ± 0.005 | 0.020 ± 0.000 | 0.134 ± 0.002 | 0.009 ± 0.000 | - | - |
| small | `grad_sum_lu_vjp` | f64 | 4 | `4x4` | - | 0.523 ± 0.002 | 0.021 ± 0.000 | 0.134 ± 0.001 | 0.010 ± 0.000 | - | - |
| small | `grad_sum_lu_vjp` | f64 | 4 | `8x8` | - | 0.532 ± 0.002 | 0.023 ± 0.000 | 0.137 ± 0.001 | 0.015 ± 0.001 | - | - |
| small | `grad_sum_matmul_backward` | f64 | 4 | `2x2` | - | 0.153 ± 0.012 | 0.006 ± 0.000 | 0.026 ± 0.000 | 0.009 ± 0.000 | - | - |
| small | `grad_sum_matmul_backward` | f64 | 4 | `4x4` | - | 0.066 ± 0.000 | 0.006 ± 0.000 | 0.028 ± 0.001 | 0.011 ± 0.001 | - | - |
| small | `grad_sum_matmul_backward` | f64 | 4 | `8x8` | - | 0.068 ± 0.000 | 0.007 ± 0.000 | 0.028 ± 0.000 | 0.012 ± 0.001 | - | - |
| small | `grad_sum_qr_jvp` | f64 | 4 | `2x2` | - | 1.220 ± 0.008 | 0.027 ± 0.000 | 0.121 ± 0.002 | 0.009 ± 0.000 | - | - |
| small | `grad_sum_qr_jvp` | f64 | 4 | `4x4` | - | 0.582 ± 0.005 | 0.028 ± 0.000 | 0.120 ± 0.002 | 0.010 ± 0.000 | - | - |
| small | `grad_sum_qr_jvp` | f64 | 4 | `8x8` | - | 0.583 ± 0.004 | 0.031 ± 0.000 | 0.122 ± 0.001 | 0.017 ± 0.001 | - | - |
| small | `grad_sum_qr_vjp` | f64 | 4 | `2x2` | - | 1.219 ± 0.002 | 0.028 ± 0.000 | 0.123 ± 0.002 | 0.008 ± 0.000 | - | - |
| small | `grad_sum_qr_vjp` | f64 | 4 | `4x4` | - | 0.557 ± 0.002 | 0.029 ± 0.000 | 0.125 ± 0.002 | 0.009 ± 0.000 | - | - |
| small | `grad_sum_qr_vjp` | f64 | 4 | `8x8` | - | 0.547 ± 0.008 | 0.031 ± 0.000 | 0.125 ± 0.001 | 0.015 ± 0.000 | - | - |
| small | `grad_sum_solve_backward` | f64 | 4 | `2x2,rhs=1` | - | 0.286 ± 0.014 | 0.021 ± 0.000 | 0.042 ± 0.000 | 0.012 ± 0.000 | - | - |
| small | `grad_sum_solve_backward` | f64 | 4 | `4x4,rhs=1` | - | 0.242 ± 0.011 | 0.021 ± 0.000 | 0.044 ± 0.001 | 0.012 ± 0.001 | - | - |
| small | `grad_sum_solve_backward` | f64 | 4 | `8x8,rhs=1` | - | 0.203 ± 0.013 | 0.023 ± 0.000 | 0.044 ± 0.001 | 0.012 ± 0.000 | - | - |
| small | `grad_sum_solve_jvp` | f64 | 4 | `2x2,rhs=1` | - | 0.243 ± 0.001 | 0.015 ± 0.000 | 0.209 ± 0.002 | 0.009 ± 0.000 | - | - |
| small | `grad_sum_solve_jvp` | f64 | 4 | `4x4,rhs=1` | - | 0.220 ± 0.001 | 0.015 ± 0.000 | 0.205 ± 0.001 | 0.009 ± 0.000 | - | - |
| small | `grad_sum_solve_jvp` | f64 | 4 | `8x8,rhs=1` | - | 0.189 ± 0.000 | 0.016 ± 0.000 | 0.210 ± 0.002 | 0.009 ± 0.000 | - | - |
| small | `grad_sum_solve_vjp` | f64 | 4 | `2x2,rhs=1` | - | 0.280 ± 0.002 | 0.014 ± 0.000 | 0.099 ± 0.001 | 0.009 ± 0.000 | - | - |
| small | `grad_sum_solve_vjp` | f64 | 4 | `4x4,rhs=1` | - | 0.236 ± 0.002 | 0.014 ± 0.000 | 0.099 ± 0.001 | 0.009 ± 0.000 | - | - |
| small | `grad_sum_solve_vjp` | f64 | 4 | `8x8,rhs=1` | - | 0.203 ± 0.001 | 0.015 ± 0.000 | 0.100 ± 0.002 | 0.010 ± 0.000 | - | - |
| small | `grad_sum_svd_s_backward` | f64 | 4 | `2x2` | - | 0.273 ± 0.014 | 0.012 ± 0.000 | 0.033 ± 0.001 | 0.009 ± 0.000 | - | - |
| small | `grad_sum_svd_s_backward` | f64 | 4 | `4x4` | - | 0.164 ± 0.011 | 0.015 ± 0.000 | 0.037 ± 0.000 | 0.011 ± 0.000 | - | - |
| small | `grad_sum_svd_s_backward` | f64 | 4 | `8x8` | - | 0.135 ± 0.003 | 0.023 ± 0.000 | 0.044 ± 0.001 | 0.017 ± 0.001 | - | - |
| small | `grad_sum_svd_s_jvp` | f64 | 4 | `2x2` | - | 0.233 ± 0.001 | 0.013 ± 0.000 | 0.120 ± 0.002 | 0.008 ± 0.000 | - | - |
| small | `grad_sum_svd_s_jvp` | f64 | 4 | `4x4` | - | 0.144 ± 0.001 | 0.016 ± 0.000 | 0.124 ± 0.002 | 0.011 ± 0.000 | - | - |
| small | `grad_sum_svd_s_jvp` | f64 | 4 | `8x8` | - | 0.124 ± 0.001 | 0.024 ± 0.000 | 0.133 ± 0.001 | 0.016 ± 0.000 | - | - |
| small | `grad_sum_svd_s_vjp` | f64 | 4 | `2x2` | - | 0.225 ± 0.001 | 0.012 ± 0.000 | 0.085 ± 0.003 | 0.009 ± 0.000 | - | - |
| small | `grad_sum_svd_s_vjp` | f64 | 4 | `4x4` | - | 0.112 ± 0.001 | 0.015 ± 0.000 | 0.086 ± 0.002 | 0.011 ± 0.000 | - | - |
| small | `grad_sum_svd_s_vjp` | f64 | 4 | `8x8` | - | 0.105 ± 0.000 | 0.023 ± 0.000 | 0.094 ± 0.002 | 0.016 ± 0.000 | - | - |
| small | `matmul` | f64 | 4 | `2x2` | - | 0.014 ± 0.000 | 0.002 ± 0.000 | 0.001 ± 0.000 | 0.007 ± 0.000 | - | - |
| small | `matmul` | f64 | 4 | `32x32` | - | 0.006 ± 0.000 | 0.006 ± 0.000 | 0.004 ± 0.000 | 0.012 ± 0.001 | - | - |
| small | `matmul` | f64 | 4 | `4x4` | - | 0.013 ± 0.000 | 0.002 ± 0.000 | 0.002 ± 0.000 | 0.007 ± 0.000 | - | - |
| small | `matmul` | f64 | 4 | `64x64` | - | 0.012 ± 0.000 | 0.011 ± 0.000 | 0.024 ± 0.000 | 0.036 ± 0.008 | - | - |
| small | `matmul` | f64 | 4 | `8x8` | - | 0.007 ± 0.000 | 0.002 ± 0.000 | 0.001 ± 0.000 | 0.009 ± 0.000 | - | - |
| small | `qr` | f64 | 4 | `2x2` | - | 0.054 ± 0.000 | 0.003 ± 0.000 | 0.006 ± 0.000 | 0.008 ± 0.000 | - | - |
| small | `qr` | f64 | 4 | `4x4` | - | 0.027 ± 0.000 | 0.003 ± 0.000 | 0.007 ± 0.000 | 0.009 ± 0.001 | - | - |
| small | `qr` | f64 | 4 | `8x8` | - | 0.027 ± 0.000 | 0.004 ± 0.000 | 0.009 ± 0.000 | 0.009 ± 0.000 | - | - |
| small | `solve` | f64 | 4 | `2x2,rhs=1` | - | 0.029 ± 0.000 | 0.004 ± 0.000 | 0.010 ± 0.000 | 0.008 ± 0.000 | - | - |
| small | `solve` | f64 | 4 | `2x2,rhs=4` | - | 0.016 ± 0.000 | 0.004 ± 0.000 | 0.009 ± 0.000 | 0.009 ± 0.000 | - | - |
| small | `solve` | f64 | 4 | `4x4,rhs=1` | - | 0.052 ± 0.000 | 0.004 ± 0.000 | 0.009 ± 0.000 | 0.008 ± 0.000 | - | - |
| small | `solve` | f64 | 4 | `4x4,rhs=4` | - | 0.016 ± 0.000 | 0.004 ± 0.000 | 0.009 ± 0.000 | 0.008 ± 0.000 | - | - |
| small | `solve` | f64 | 4 | `8x8,rhs=1` | - | 0.026 ± 0.000 | 0.004 ± 0.000 | 0.010 ± 0.000 | 0.009 ± 0.000 | - | - |
| small | `solve` | f64 | 4 | `8x8,rhs=4` | - | 0.026 ± 0.000 | 0.004 ± 0.000 | 0.012 ± 0.000 | 0.009 ± 0.000 | - | - |
| small | `svd` | f64 | 4 | `2x2` | - | 0.081 ± 0.000 | 0.004 ± 0.000 | 0.006 ± 0.000 | 0.010 ± 0.000 | - | - |
| small | `svd` | f64 | 4 | `4x4` | - | 0.064 ± 0.000 | 0.006 ± 0.000 | 0.009 ± 0.000 | 0.012 ± 0.000 | - | - |
| small | `svd` | f64 | 4 | `8x8` | - | 0.055 ± 0.000 | 0.010 ± 0.000 | 0.014 ± 0.001 | 0.017 ± 0.001 | - | - |

### Cross-Backend Spread Audit

Rows with a successful cell more than 10x faster than the slowest successful cell are flagged for operation-specific review. This cross-backend spread check is a warning, not a correctness verdict.

- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=4, shape=`2x2xbatch16 (native batch layout)`): `pytorch-cpu` is 10.6x faster than the slowest successful cell (`jax-cpu`, 0.096 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=4, shape=`2x2xbatch16 (native batch layout)`): `tenferro-eager` is 51.7x faster than the slowest successful cell (`jax-cpu`, 0.096 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=4, shape=`2x2xbatch16 (native batch layout)`): `tenferro-trace` is 49.3x faster than the slowest successful cell (`jax-cpu`, 0.096 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=4, shape=`2x2xbatch64 (native batch layout)`): `tenferro-eager` is 70.2x faster than the slowest successful cell (`jax-cpu`, 0.107 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=4, shape=`2x2xbatch64 (native batch layout)`): `tenferro-trace` is 51.8x faster than the slowest successful cell (`jax-cpu`, 0.107 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=4, shape=`4x4xbatch1024 (native batch layout)`): `tenferro-eager` is 12.7x faster than the slowest successful cell (`jax-cpu`, 0.205 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=4, shape=`4x4xbatch1024 (native batch layout)`): `tenferro-trace` is 12.6x faster than the slowest successful cell (`jax-cpu`, 0.205 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=4, shape=`4x4xbatch16 (native batch layout)`): `tenferro-eager` is 66.7x faster than the slowest successful cell (`jax-cpu`, 0.109 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=4, shape=`4x4xbatch16 (native batch layout)`): `tenferro-trace` is 49.2x faster than the slowest successful cell (`jax-cpu`, 0.109 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=4, shape=`4x4xbatch64 (native batch layout)`): `tenferro-eager` is 48.8x faster than the slowest successful cell (`jax-cpu`, 0.114 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=4, shape=`4x4xbatch64 (native batch layout)`): `tenferro-trace` is 38.6x faster than the slowest successful cell (`jax-cpu`, 0.114 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/grad_sum_batched_matmul_backward` (f64, threads=4, shape=`2x2xbatch16 (native batch layout)`): `tenferro-trace` is 10.2x faster than the slowest successful cell (`pytorch-cpu`, 0.064 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/grad_sum_batched_matmul_backward` (f64, threads=4, shape=`2x2xbatch64 (native batch layout)`): `tenferro-trace` is 10.2x faster than the slowest successful cell (`pytorch-cpu`, 0.068 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/eigh` (f64, threads=4, shape=`2x2`): `pytorch-cpu` is 11.8x faster than the slowest successful cell (`tenferro-eager`, 0.054 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/eigh` (f64, threads=4, shape=`2x2`): `tenferro-trace` is 18.0x faster than the slowest successful cell (`tenferro-eager`, 0.054 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/eigh` (f64, threads=4, shape=`4x4`): `tenferro-trace` is 12.8x faster than the slowest successful cell (`tenferro-eager`, 0.051 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/einsum_ij_jk_ik` (f64, threads=4, shape=`2x2`): `pytorch-cpu` is 11.7x faster than the slowest successful cell (`jax-cpu`, 0.096 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/einsum_ij_jk_ik` (f64, threads=4, shape=`2x2`): `tenferro-trace` is 19.6x faster than the slowest successful cell (`jax-cpu`, 0.096 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/einsum_ij_jk_ik` (f64, threads=4, shape=`4x4`): `pytorch-cpu` is 11.5x faster than the slowest successful cell (`jax-cpu`, 0.095 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/einsum_ij_jk_ik` (f64, threads=4, shape=`4x4`): `tenferro-trace` is 19.2x faster than the slowest successful cell (`jax-cpu`, 0.095 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/einsum_ij_jk_ik` (f64, threads=4, shape=`8x8`): `pytorch-cpu` is 12.1x faster than the slowest successful cell (`jax-cpu`, 0.109 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/einsum_ij_jk_ik` (f64, threads=4, shape=`8x8`): `tenferro-trace` is 21.7x faster than the slowest successful cell (`jax-cpu`, 0.109 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_eigh_jvp` (f64, threads=4, shape=`2x2`): `jax-cpu` is 46.3x faster than the slowest successful cell (`tenferro-eager`, 0.355 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_eigh_jvp` (f64, threads=4, shape=`2x2`): `tenferro-trace` is 20.1x faster than the slowest successful cell (`tenferro-eager`, 0.355 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_eigh_jvp` (f64, threads=4, shape=`4x4`): `jax-cpu` is 20.4x faster than the slowest successful cell (`tenferro-eager`, 0.191 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_eigh_jvp` (f64, threads=4, shape=`8x8`): `jax-cpu` is 11.7x faster than the slowest successful cell (`tenferro-eager`, 0.169 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_eigh_vjp` (f64, threads=4, shape=`2x2`): `jax-cpu` is 44.8x faster than the slowest successful cell (`tenferro-eager`, 0.350 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_eigh_vjp` (f64, threads=4, shape=`2x2`): `tenferro-trace` is 21.1x faster than the slowest successful cell (`tenferro-eager`, 0.350 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_eigh_vjp` (f64, threads=4, shape=`4x4`): `jax-cpu` is 19.7x faster than the slowest successful cell (`tenferro-eager`, 0.189 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_eigh_vjp` (f64, threads=4, shape=`4x4`): `tenferro-trace` is 10.1x faster than the slowest successful cell (`tenferro-eager`, 0.189 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_eigh_vjp` (f64, threads=4, shape=`8x8`): `jax-cpu` is 11.1x faster than the slowest successful cell (`tenferro-eager`, 0.167 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_lu_jvp` (f64, threads=4, shape=`2x2`): `jax-cpu` is 138.7x faster than the slowest successful cell (`tenferro-eager`, 1.210 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_lu_jvp` (f64, threads=4, shape=`2x2`): `tenferro-trace` is 54.7x faster than the slowest successful cell (`tenferro-eager`, 1.210 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_lu_jvp` (f64, threads=4, shape=`4x4`): `jax-cpu` is 58.5x faster than the slowest successful cell (`tenferro-eager`, 0.554 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_lu_jvp` (f64, threads=4, shape=`4x4`): `tenferro-trace` is 24.6x faster than the slowest successful cell (`tenferro-eager`, 0.554 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_lu_jvp` (f64, threads=4, shape=`8x8`): `jax-cpu` is 36.0x faster than the slowest successful cell (`tenferro-eager`, 0.575 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_lu_jvp` (f64, threads=4, shape=`8x8`): `tenferro-trace` is 23.9x faster than the slowest successful cell (`tenferro-eager`, 0.575 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_lu_vjp` (f64, threads=4, shape=`2x2`): `jax-cpu` is 133.0x faster than the slowest successful cell (`tenferro-eager`, 1.176 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_lu_vjp` (f64, threads=4, shape=`2x2`): `tenferro-trace` is 57.8x faster than the slowest successful cell (`tenferro-eager`, 1.176 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_lu_vjp` (f64, threads=4, shape=`4x4`): `jax-cpu` is 54.6x faster than the slowest successful cell (`tenferro-eager`, 0.523 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_lu_vjp` (f64, threads=4, shape=`4x4`): `tenferro-trace` is 25.1x faster than the slowest successful cell (`tenferro-eager`, 0.523 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_lu_vjp` (f64, threads=4, shape=`8x8`): `jax-cpu` is 36.2x faster than the slowest successful cell (`tenferro-eager`, 0.532 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_lu_vjp` (f64, threads=4, shape=`8x8`): `tenferro-trace` is 23.5x faster than the slowest successful cell (`tenferro-eager`, 0.532 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_matmul_backward` (f64, threads=4, shape=`2x2`): `jax-cpu` is 16.7x faster than the slowest successful cell (`tenferro-eager`, 0.153 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_matmul_backward` (f64, threads=4, shape=`2x2`): `tenferro-trace` is 25.7x faster than the slowest successful cell (`tenferro-eager`, 0.153 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_matmul_backward` (f64, threads=4, shape=`4x4`): `tenferro-trace` is 10.9x faster than the slowest successful cell (`tenferro-eager`, 0.066 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_matmul_backward` (f64, threads=4, shape=`8x8`): `tenferro-trace` is 10.2x faster than the slowest successful cell (`tenferro-eager`, 0.068 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_qr_jvp` (f64, threads=4, shape=`2x2`): `jax-cpu` is 143.2x faster than the slowest successful cell (`tenferro-eager`, 1.220 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_qr_jvp` (f64, threads=4, shape=`2x2`): `pytorch-cpu` is 10.1x faster than the slowest successful cell (`tenferro-eager`, 1.220 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_qr_jvp` (f64, threads=4, shape=`2x2`): `tenferro-trace` is 44.8x faster than the slowest successful cell (`tenferro-eager`, 1.220 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_qr_jvp` (f64, threads=4, shape=`4x4`): `jax-cpu` is 58.8x faster than the slowest successful cell (`tenferro-eager`, 0.582 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_qr_jvp` (f64, threads=4, shape=`4x4`): `tenferro-trace` is 20.7x faster than the slowest successful cell (`tenferro-eager`, 0.582 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_qr_jvp` (f64, threads=4, shape=`8x8`): `jax-cpu` is 35.1x faster than the slowest successful cell (`tenferro-eager`, 0.583 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_qr_jvp` (f64, threads=4, shape=`8x8`): `tenferro-trace` is 18.8x faster than the slowest successful cell (`tenferro-eager`, 0.583 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_qr_vjp` (f64, threads=4, shape=`2x2`): `jax-cpu` is 148.9x faster than the slowest successful cell (`tenferro-eager`, 1.219 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_qr_vjp` (f64, threads=4, shape=`2x2`): `tenferro-trace` is 44.1x faster than the slowest successful cell (`tenferro-eager`, 1.219 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_qr_vjp` (f64, threads=4, shape=`4x4`): `jax-cpu` is 59.1x faster than the slowest successful cell (`tenferro-eager`, 0.557 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_qr_vjp` (f64, threads=4, shape=`4x4`): `tenferro-trace` is 19.5x faster than the slowest successful cell (`tenferro-eager`, 0.557 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_qr_vjp` (f64, threads=4, shape=`8x8`): `jax-cpu` is 37.0x faster than the slowest successful cell (`tenferro-eager`, 0.547 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_qr_vjp` (f64, threads=4, shape=`8x8`): `tenferro-trace` is 17.5x faster than the slowest successful cell (`tenferro-eager`, 0.547 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_solve_backward` (f64, threads=4, shape=`2x2,rhs=1`): `jax-cpu` is 23.8x faster than the slowest successful cell (`tenferro-eager`, 0.286 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_solve_backward` (f64, threads=4, shape=`2x2,rhs=1`): `tenferro-trace` is 13.4x faster than the slowest successful cell (`tenferro-eager`, 0.286 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_solve_backward` (f64, threads=4, shape=`4x4,rhs=1`): `jax-cpu` is 19.3x faster than the slowest successful cell (`tenferro-eager`, 0.242 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_solve_backward` (f64, threads=4, shape=`4x4,rhs=1`): `tenferro-trace` is 11.5x faster than the slowest successful cell (`tenferro-eager`, 0.242 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_solve_backward` (f64, threads=4, shape=`8x8,rhs=1`): `jax-cpu` is 16.2x faster than the slowest successful cell (`tenferro-eager`, 0.203 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_solve_jvp` (f64, threads=4, shape=`2x2,rhs=1`): `jax-cpu` is 28.1x faster than the slowest successful cell (`tenferro-eager`, 0.243 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_solve_jvp` (f64, threads=4, shape=`2x2,rhs=1`): `tenferro-trace` is 16.3x faster than the slowest successful cell (`tenferro-eager`, 0.243 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_solve_jvp` (f64, threads=4, shape=`4x4,rhs=1`): `jax-cpu` is 25.3x faster than the slowest successful cell (`tenferro-eager`, 0.220 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_solve_jvp` (f64, threads=4, shape=`4x4,rhs=1`): `tenferro-trace` is 14.7x faster than the slowest successful cell (`tenferro-eager`, 0.220 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_solve_jvp` (f64, threads=4, shape=`8x8,rhs=1`): `jax-cpu` is 22.9x faster than the slowest successful cell (`pytorch-cpu`, 0.210 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_solve_jvp` (f64, threads=4, shape=`8x8,rhs=1`): `tenferro-trace` is 13.1x faster than the slowest successful cell (`pytorch-cpu`, 0.210 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_solve_vjp` (f64, threads=4, shape=`2x2,rhs=1`): `jax-cpu` is 30.2x faster than the slowest successful cell (`tenferro-eager`, 0.280 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_solve_vjp` (f64, threads=4, shape=`2x2,rhs=1`): `tenferro-trace` is 19.4x faster than the slowest successful cell (`tenferro-eager`, 0.280 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_solve_vjp` (f64, threads=4, shape=`4x4,rhs=1`): `jax-cpu` is 24.9x faster than the slowest successful cell (`tenferro-eager`, 0.236 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_solve_vjp` (f64, threads=4, shape=`4x4,rhs=1`): `tenferro-trace` is 16.5x faster than the slowest successful cell (`tenferro-eager`, 0.236 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_solve_vjp` (f64, threads=4, shape=`8x8,rhs=1`): `jax-cpu` is 20.4x faster than the slowest successful cell (`tenferro-eager`, 0.203 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_solve_vjp` (f64, threads=4, shape=`8x8,rhs=1`): `tenferro-trace` is 13.4x faster than the slowest successful cell (`tenferro-eager`, 0.203 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_svd_s_backward` (f64, threads=4, shape=`2x2`): `jax-cpu` is 29.4x faster than the slowest successful cell (`tenferro-eager`, 0.273 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_svd_s_backward` (f64, threads=4, shape=`2x2`): `tenferro-trace` is 23.2x faster than the slowest successful cell (`tenferro-eager`, 0.273 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_svd_s_backward` (f64, threads=4, shape=`4x4`): `jax-cpu` is 14.7x faster than the slowest successful cell (`tenferro-eager`, 0.164 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_svd_s_backward` (f64, threads=4, shape=`4x4`): `tenferro-trace` is 11.0x faster than the slowest successful cell (`tenferro-eager`, 0.164 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_svd_s_jvp` (f64, threads=4, shape=`2x2`): `jax-cpu` is 27.9x faster than the slowest successful cell (`tenferro-eager`, 0.233 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_svd_s_jvp` (f64, threads=4, shape=`2x2`): `tenferro-trace` is 17.9x faster than the slowest successful cell (`tenferro-eager`, 0.233 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_svd_s_jvp` (f64, threads=4, shape=`4x4`): `jax-cpu` is 13.3x faster than the slowest successful cell (`tenferro-eager`, 0.144 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_svd_s_vjp` (f64, threads=4, shape=`2x2`): `jax-cpu` is 25.6x faster than the slowest successful cell (`tenferro-eager`, 0.225 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_svd_s_vjp` (f64, threads=4, shape=`2x2`): `tenferro-trace` is 19.2x faster than the slowest successful cell (`tenferro-eager`, 0.225 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/matmul` (f64, threads=4, shape=`2x2`): `pytorch-cpu` is 10.4x faster than the slowest successful cell (`tenferro-eager`, 0.014 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/qr` (f64, threads=4, shape=`2x2`): `tenferro-trace` is 18.2x faster than the slowest successful cell (`tenferro-eager`, 0.054 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/solve` (f64, threads=4, shape=`4x4,rhs=1`): `tenferro-trace` is 14.3x faster than the slowest successful cell (`tenferro-eager`, 0.052 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/svd` (f64, threads=4, shape=`2x2`): `pytorch-cpu` is 13.1x faster than the slowest successful cell (`tenferro-eager`, 0.081 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/svd` (f64, threads=4, shape=`2x2`): `tenferro-trace` is 19.1x faster than the slowest successful cell (`tenferro-eager`, 0.081 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/svd` (f64, threads=4, shape=`4x4`): `tenferro-trace` is 11.4x faster than the slowest successful cell (`tenferro-eager`, 0.064 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.

### Physical Bound Audit

This independent check derives minimum logical bytes from dtype and shape for materializing public API operations, plus conservative operation FLOPs for reductions, Frobenius norms, matrix products, triangular solves, and recognized dense linalg families. Decorated shapes (`->`, `rhs=`, and `+`) are parsed explicitly. Operations whose touched region cannot be inferred conservatively from the reported shape are left unmodeled. It assumes at most 100 GB/s and 50 GFLOP/s per requested CPU thread, capped at 1000 GB/s and 3200 GFLOP/s. A cell more than 10x faster than the resulting lower bound is flagged. These deliberately generous ceilings are a sanity screen, not a performance gate.

No cell exceeded the conservative physical bound by more than 10x.
