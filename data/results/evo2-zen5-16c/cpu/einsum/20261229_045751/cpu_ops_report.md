# CPU Benchmark Results

- Suite: `cpu/cpu_ops`
- Target profile: `evo2-zen5-16c`
- Suite file: `benchmarks/cpu/einsum.yaml`
- Run metadata: `data/results/evo2-zen5-16c/cpu/einsum/20261229_045751/run.yaml`
- Timestamp: `2026-12-28T19:57:51.667721+00:00`

Latest run: `./scripts/run_all.sh 8`.

This file is generated from one CPU ops run under `data/results/evo2-zen5-16c/cpu/einsum/20261229_045751`.

- tenferro-rs commit: `99666418ed3522d8b4369101ccf3826fdb006a39`

## CPU Information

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

## Thread Environment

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

## Tenferro CPU BLAS Backend

- tenferro-rs features: `native`

## Python Backend Providers

- PyTorch: BLAS provider `mkl`, version `2.12.0+cpu`, BLAS_INFO `mkl`, LAPACK_INFO `mkl`
  - linked BLAS/LAPACK libs: `/home/shinaoka/work/evo2-weekly-2026-12-28/checkout/.venv/lib/python3.12/site-packages/torch/lib/libgomp.so.1`
- JAX: dot backend `xla_cpu`, version `0.10.1`, jaxlib `0.10.1`, default backend `cpu`, LAPACK provider `none_detected`

## Threads: 8

- CSV: `data/results/evo2-zen5-16c/cpu/einsum/20261229_045751/cpu_ops_t8_20261229_045751.csv`

## CPU Benchmark Items

Small rows use time/memory-bounded batches, normalized per operation. Tenferro eager/trace share a CPU execution scope outside timing. Eager primal and backward rows reuse a borrowed session entered before sampling. A backward row times the forward pass plus `EagerTensor::backward` run through that session's engine, one operation per sample; its gradients are checked against scalar references before timing, and accumulated gradients are cleared after every sample, outside timing. Raw JSONL records contain batch durations and operation counts.

Median ± IQR (ms). Missing backends are shown as `-`.

| suite | benchmark | dtype | threads | shape | tenferro-rs direct API (ms) | tenferro-rs eager mode (ms) | tenferro-rs trace mode (ms) | PyTorch Python (ms) | JAX Python (XLA CPU) (ms) | Julia (Base/LinearAlgebra) (ms) | Julia (Strided.jl) (ms) |
|---|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|
| batched | `batched_eigh` | f64 | 8 | `16x16xbatch1024 (native batch layout)` | - | 2.411 ± 0.005 | 2.416 ± 0.005 | 18.037 ± 0.033 | 6.964 ± 2.095 | - | - |
| batched | `batched_eigh` | f64 | 8 | `16x16xbatch16 (native batch layout)` | - | 0.045 ± 0.000 | 0.044 ± 0.000 | 0.273 ± 0.001 | 0.244 ± 0.004 | - | - |
| batched | `batched_eigh` | f64 | 8 | `16x16xbatch256 (native batch layout)` | - | 0.602 ± 0.002 | 0.605 ± 0.001 | 4.549 ± 0.005 | 1.645 ± 0.127 | - | - |
| batched | `batched_eigh` | f64 | 8 | `16x16xbatch64 (native batch layout)` | - | 0.157 ± 0.000 | 0.157 ± 0.001 | 1.121 ± 0.003 | 0.404 ± 0.016 | - | - |
| batched | `batched_eigh` | f64 | 8 | `2x2xbatch1024 (native batch layout)` | - | 0.417 ± 0.000 | 0.415 ± 0.001 | 0.333 ± 0.001 | 0.281 ± 0.001 | - | - |
| batched | `batched_eigh` | f64 | 8 | `2x2xbatch16 (native batch layout)` | - | 0.013 ± 0.000 | 0.011 ± 0.000 | 0.011 ± 0.000 | 0.011 ± 0.000 | - | - |
| batched | `batched_eigh` | f64 | 8 | `2x2xbatch256 (native batch layout)` | - | 0.108 ± 0.000 | 0.107 ± 0.000 | 0.090 ± 0.002 | 0.073 ± 0.001 | - | - |
| batched | `batched_eigh` | f64 | 8 | `2x2xbatch64 (native batch layout)` | - | 0.030 ± 0.000 | 0.030 ± 0.000 | 0.026 ± 0.000 | 0.021 ± 0.000 | - | - |
| batched | `batched_eigh` | f64 | 8 | `4x4xbatch1024 (native batch layout)` | - | 0.245 ± 0.000 | 0.244 ± 0.000 | 1.743 ± 0.003 | 1.125 ± 0.010 | - | - |
| batched | `batched_eigh` | f64 | 8 | `4x4xbatch16 (native batch layout)` | - | 0.035 ± 0.000 | 0.033 ± 0.000 | 0.033 ± 0.000 | 0.034 ± 0.000 | - | - |
| batched | `batched_eigh` | f64 | 8 | `4x4xbatch256 (native batch layout)` | - | 0.474 ± 0.000 | 0.474 ± 0.000 | 0.437 ± 0.000 | 0.437 ± 0.002 | - | - |
| batched | `batched_eigh` | f64 | 8 | `4x4xbatch64 (native batch layout)` | - | 0.121 ± 0.000 | 0.121 ± 0.000 | 0.114 ± 0.000 | 0.112 ± 0.000 | - | - |
| batched | `batched_eigh` | f64 | 8 | `8x8xbatch1024 (native batch layout)` | - | 0.679 ± 0.001 | 0.679 ± 0.002 | 5.249 ± 0.008 | 2.322 ± 0.078 | - | - |
| batched | `batched_eigh` | f64 | 8 | `8x8xbatch16 (native batch layout)` | - | 0.087 ± 0.000 | 0.086 ± 0.000 | 0.087 ± 0.000 | 0.098 ± 0.000 | - | - |
| batched | `batched_eigh` | f64 | 8 | `8x8xbatch256 (native batch layout)` | - | 0.176 ± 0.000 | 0.175 ± 0.000 | 1.316 ± 0.001 | 0.560 ± 0.011 | - | - |
| batched | `batched_eigh` | f64 | 8 | `8x8xbatch64 (native batch layout)` | - | 0.050 ± 0.000 | 0.050 ± 0.000 | 0.332 ± 0.001 | 0.374 ± 0.000 | - | - |
| batched | `batched_matmul_ikb_kjb_ijb` | f64 | 8 | `16x16xbatch1024 (native batch layout)` | - | 0.033 ± 0.000 | 0.034 ± 0.000 | 0.129 ± 0.005 | 0.801 ± 0.009 | - | - |
| batched | `batched_matmul_ikb_kjb_ijb` | f64 | 8 | `16x16xbatch16 (native batch layout)` | - | 0.006 ± 0.000 | 0.007 ± 0.000 | 0.013 ± 0.000 | 0.097 ± 0.001 | - | - |
| batched | `batched_matmul_ikb_kjb_ijb` | f64 | 8 | `16x16xbatch256 (native batch layout)` | - | 0.013 ± 0.000 | 0.014 ± 0.000 | 0.035 ± 0.001 | 0.166 ± 0.003 | - | - |
| batched | `batched_matmul_ikb_kjb_ijb` | f64 | 8 | `16x16xbatch64 (native batch layout)` | - | 0.008 ± 0.000 | 0.009 ± 0.000 | 0.018 ± 0.000 | 0.100 ± 0.001 | - | - |
| batched | `batched_matmul_ikb_kjb_ijb` | f64 | 8 | `2x2xbatch1024 (native batch layout)` | - | 0.003 ± 0.000 | 0.004 ± 0.000 | 0.029 ± 0.000 | 0.097 ± 0.001 | - | - |
| batched | `batched_matmul_ikb_kjb_ijb` | f64 | 8 | `2x2xbatch16 (native batch layout)` | - | 0.003 ± 0.000 | 0.003 ± 0.000 | 0.010 ± 0.000 | 0.093 ± 0.002 | - | - |
| batched | `batched_matmul_ikb_kjb_ijb` | f64 | 8 | `2x2xbatch256 (native batch layout)` | - | 0.002 ± 0.000 | 0.003 ± 0.000 | 0.015 ± 0.000 | 0.096 ± 0.001 | - | - |
| batched | `batched_matmul_ikb_kjb_ijb` | f64 | 8 | `2x2xbatch64 (native batch layout)` | - | 0.002 ± 0.000 | 0.003 ± 0.000 | 0.011 ± 0.000 | 0.095 ± 0.001 | - | - |
| batched | `batched_matmul_ikb_kjb_ijb` | f64 | 8 | `4x4xbatch1024 (native batch layout)` | - | 0.008 ± 0.000 | 0.009 ± 0.000 | 0.043 ± 0.000 | 0.182 ± 0.001 | - | - |
| batched | `batched_matmul_ikb_kjb_ijb` | f64 | 8 | `4x4xbatch16 (native batch layout)` | - | 0.002 ± 0.000 | 0.003 ± 0.000 | 0.011 ± 0.000 | 0.096 ± 0.001 | - | - |
| batched | `batched_matmul_ikb_kjb_ijb` | f64 | 8 | `4x4xbatch256 (native batch layout)` | - | 0.006 ± 0.000 | 0.008 ± 0.000 | 0.034 ± 0.000 | 0.096 ± 0.001 | - | - |
| batched | `batched_matmul_ikb_kjb_ijb` | f64 | 8 | `4x4xbatch64 (native batch layout)` | - | 0.003 ± 0.000 | 0.004 ± 0.000 | 0.016 ± 0.000 | 0.095 ± 0.001 | - | - |
| batched | `batched_matmul_ikb_kjb_ijb` | f64 | 8 | `8x8xbatch1024 (native batch layout)` | - | 0.023 ± 0.000 | 0.023 ± 0.000 | 0.034 ± 0.000 | 0.295 ± 0.001 | - | - |
| batched | `batched_matmul_ikb_kjb_ijb` | f64 | 8 | `8x8xbatch16 (native batch layout)` | - | 0.004 ± 0.000 | 0.005 ± 0.000 | 0.012 ± 0.000 | 0.097 ± 0.000 | - | - |
| batched | `batched_matmul_ikb_kjb_ijb` | f64 | 8 | `8x8xbatch256 (native batch layout)` | - | 0.010 ± 0.000 | 0.011 ± 0.000 | 0.018 ± 0.000 | 0.102 ± 0.001 | - | - |
| batched | `batched_matmul_ikb_kjb_ijb` | f64 | 8 | `8x8xbatch64 (native batch layout)` | - | 0.008 ± 0.000 | 0.009 ± 0.000 | 0.013 ± 0.000 | 0.097 ± 0.000 | - | - |
| batched | `batched_qr` | f64 | 8 | `16x16xbatch1024 (native batch layout)` | - | 0.482 ± 0.002 | 0.483 ± 0.006 | 3.682 ± 0.015 | 1.291 ± 0.342 | - | - |
| batched | `batched_qr` | f64 | 8 | `16x16xbatch16 (native batch layout)` | - | 0.016 ± 0.000 | 0.016 ± 0.000 | 0.064 ± 0.000 | 0.089 ± 0.000 | - | - |
| batched | `batched_qr` | f64 | 8 | `16x16xbatch256 (native batch layout)` | - | 0.125 ± 0.000 | 0.125 ± 0.000 | 0.939 ± 0.008 | 0.352 ± 0.019 | - | - |
| batched | `batched_qr` | f64 | 8 | `16x16xbatch64 (native batch layout)` | - | 0.038 ± 0.000 | 0.037 ± 0.000 | 0.244 ± 0.001 | 0.242 ± 0.006 | - | - |
| batched | `batched_qr` | f64 | 8 | `2x2xbatch1024 (native batch layout)` | - | 0.271 ± 0.000 | 0.238 ± 0.000 | 0.135 ± 0.000 | 0.215 ± 0.000 | - | - |
| batched | `batched_qr` | f64 | 8 | `2x2xbatch16 (native batch layout)` | - | 0.011 ± 0.000 | 0.009 ± 0.000 | 0.007 ± 0.000 | 0.010 ± 0.000 | - | - |
| batched | `batched_qr` | f64 | 8 | `2x2xbatch256 (native batch layout)` | - | 0.071 ± 0.000 | 0.063 ± 0.000 | 0.038 ± 0.000 | 0.057 ± 0.000 | - | - |
| batched | `batched_qr` | f64 | 8 | `2x2xbatch64 (native batch layout)` | - | 0.021 ± 0.000 | 0.019 ± 0.000 | 0.013 ± 0.000 | 0.020 ± 0.000 | - | - |
| batched | `batched_qr` | f64 | 8 | `4x4xbatch1024 (native batch layout)` | - | 0.081 ± 0.000 | 0.080 ± 0.000 | 0.414 ± 0.000 | 0.628 ± 0.002 | - | - |
| batched | `batched_qr` | f64 | 8 | `4x4xbatch16 (native batch layout)` | - | 0.015 ± 0.000 | 0.013 ± 0.000 | 0.012 ± 0.000 | 0.017 ± 0.000 | - | - |
| batched | `batched_qr` | f64 | 8 | `4x4xbatch256 (native batch layout)` | - | 0.149 ± 0.000 | 0.138 ± 0.000 | 0.108 ± 0.001 | 0.160 ± 0.000 | - | - |
| batched | `batched_qr` | f64 | 8 | `4x4xbatch64 (native batch layout)` | - | 0.041 ± 0.000 | 0.038 ± 0.000 | 0.031 ± 0.000 | 0.043 ± 0.000 | - | - |
| batched | `batched_qr` | f64 | 8 | `8x8xbatch1024 (native batch layout)` | - | 0.187 ± 0.001 | 0.187 ± 0.000 | 1.072 ± 0.002 | 0.631 ± 0.010 | - | - |
| batched | `batched_qr` | f64 | 8 | `8x8xbatch16 (native batch layout)` | - | 0.027 ± 0.000 | 0.025 ± 0.000 | 0.022 ± 0.000 | 0.032 ± 0.000 | - | - |
| batched | `batched_qr` | f64 | 8 | `8x8xbatch256 (native batch layout)` | - | 0.053 ± 0.000 | 0.052 ± 0.000 | 0.281 ± 0.000 | 0.448 ± 0.002 | - | - |
| batched | `batched_qr` | f64 | 8 | `8x8xbatch64 (native batch layout)` | - | 0.091 ± 0.000 | 0.088 ± 0.000 | 0.074 ± 0.000 | 0.115 ± 0.000 | - | - |
| batched | `batched_solve` | f64 | 8 | `16x16xbatch1024 (native batch layout),rhs=1` | - | 0.224 ± 0.002 | 0.272 ± 0.003 | 0.474 ± 0.004 | 1.172 ± 0.086 | - | - |
| batched | `batched_solve` | f64 | 8 | `16x16xbatch16 (native batch layout),rhs=1` | - | 0.032 ± 0.000 | 0.029 ± 0.000 | 0.024 ± 0.000 | 0.039 ± 0.000 | - | - |
| batched | `batched_solve` | f64 | 8 | `16x16xbatch256 (native batch layout),rhs=1` | - | 0.064 ± 0.000 | 0.071 ± 0.000 | 0.142 ± 0.001 | 0.332 ± 0.010 | - | - |
| batched | `batched_solve` | f64 | 8 | `16x16xbatch64 (native batch layout),rhs=1` | - | 0.023 ± 0.000 | 0.024 ± 0.000 | 0.051 ± 0.000 | 0.132 ± 0.005 | - | - |
| batched | `batched_solve` | f64 | 8 | `2x2xbatch1024 (native batch layout),rhs=1` | - | 0.164 ± 0.000 | 0.126 ± 0.000 | 0.055 ± 0.000 | 0.230 ± 0.000 | - | - |
| batched | `batched_solve` | f64 | 8 | `2x2xbatch16 (native batch layout),rhs=1` | - | 0.010 ± 0.000 | 0.009 ± 0.000 | 0.014 ± 0.000 | 0.010 ± 0.000 | - | - |
| batched | `batched_solve` | f64 | 8 | `2x2xbatch256 (native batch layout),rhs=1` | - | 0.045 ± 0.000 | 0.035 ± 0.000 | 0.025 ± 0.000 | 0.062 ± 0.000 | - | - |
| batched | `batched_solve` | f64 | 8 | `2x2xbatch64 (native batch layout),rhs=1` | - | 0.015 ± 0.000 | 0.012 ± 0.000 | 0.017 ± 0.000 | 0.019 ± 0.000 | - | - |
| batched | `batched_solve` | f64 | 8 | `4x4xbatch1024 (native batch layout),rhs=1` | - | 0.040 ± 0.000 | 0.050 ± 0.000 | 0.076 ± 0.000 | 0.327 ± 0.001 | - | - |
| batched | `batched_solve` | f64 | 8 | `4x4xbatch16 (native batch layout),rhs=1` | - | 0.009 ± 0.000 | 0.008 ± 0.000 | 0.015 ± 0.000 | 0.013 ± 0.000 | - | - |
| batched | `batched_solve` | f64 | 8 | `4x4xbatch256 (native batch layout),rhs=1` | - | 0.063 ± 0.000 | 0.053 ± 0.000 | 0.030 ± 0.000 | 0.086 ± 0.000 | - | - |
| batched | `batched_solve` | f64 | 8 | `4x4xbatch64 (native batch layout),rhs=1` | - | 0.019 ± 0.000 | 0.017 ± 0.000 | 0.019 ± 0.000 | 0.026 ± 0.000 | - | - |
| batched | `batched_solve` | f64 | 8 | `8x8xbatch1024 (native batch layout),rhs=1` | - | 0.090 ± 0.000 | 0.098 ± 0.001 | 0.206 ± 0.001 | 0.630 ± 0.023 | - | - |
| batched | `batched_solve` | f64 | 8 | `8x8xbatch16 (native batch layout),rhs=1` | - | 0.015 ± 0.000 | 0.014 ± 0.000 | 0.019 ± 0.000 | 0.014 ± 0.001 | - | - |
| batched | `batched_solve` | f64 | 8 | `8x8xbatch256 (native batch layout),rhs=1` | - | 0.029 ± 0.000 | 0.031 ± 0.000 | 0.068 ± 0.000 | 0.171 ± 0.001 | - | - |
| batched | `batched_solve` | f64 | 8 | `8x8xbatch64 (native batch layout),rhs=1` | - | 0.044 ± 0.000 | 0.039 ± 0.000 | 0.028 ± 0.000 | 0.049 ± 0.000 | - | - |
| batched | `batched_svd` | f64 | 8 | `16x16xbatch1024 (native batch layout)` | - | 3.432 ± 0.005 | 3.438 ± 0.008 | 39.891 ± 0.023 | 6.225 ± 4.857 | - | - |
| batched | `batched_svd` | f64 | 8 | `16x16xbatch16 (native batch layout)` | - | 0.063 ± 0.000 | 0.063 ± 0.000 | 0.613 ± 0.001 | 0.236 ± 0.006 | - | - |
| batched | `batched_svd` | f64 | 8 | `16x16xbatch256 (native batch layout)` | - | 0.865 ± 0.001 | 0.867 ± 0.001 | 10.029 ± 0.010 | 2.635 ± 0.328 | - | - |
| batched | `batched_svd` | f64 | 8 | `16x16xbatch64 (native batch layout)` | - | 0.225 ± 0.000 | 0.226 ± 0.000 | 2.497 ± 0.005 | 0.704 ± 0.208 | - | - |
| batched | `batched_svd` | f64 | 8 | `2x2xbatch1024 (native batch layout)` | - | 0.971 ± 0.004 | 0.965 ± 0.004 | 0.878 ± 0.002 | 1.023 ± 0.001 | - | - |
| batched | `batched_svd` | f64 | 8 | `2x2xbatch16 (native batch layout)` | - | 0.024 ± 0.000 | 0.021 ± 0.000 | 0.020 ± 0.000 | 0.025 ± 0.000 | - | - |
| batched | `batched_svd` | f64 | 8 | `2x2xbatch256 (native batch layout)` | - | 0.248 ± 0.001 | 0.245 ± 0.002 | 0.224 ± 0.000 | 0.261 ± 0.002 | - | - |
| batched | `batched_svd` | f64 | 8 | `2x2xbatch64 (native batch layout)` | - | 0.066 ± 0.000 | 0.065 ± 0.000 | 0.061 ± 0.000 | 0.073 ± 0.001 | - | - |
| batched | `batched_svd` | f64 | 8 | `4x4xbatch1024 (native batch layout)` | - | 0.358 ± 0.001 | 0.358 ± 0.000 | 3.538 ± 0.003 | 1.104 ± 0.007 | - | - |
| batched | `batched_svd` | f64 | 8 | `4x4xbatch16 (native batch layout)` | - | 0.049 ± 0.000 | 0.048 ± 0.000 | 0.062 ± 0.000 | 0.061 ± 0.000 | - | - |
| batched | `batched_svd` | f64 | 8 | `4x4xbatch256 (native batch layout)` | - | 0.700 ± 0.001 | 0.693 ± 0.000 | 0.891 ± 0.001 | 0.842 ± 0.001 | - | - |
| batched | `batched_svd` | f64 | 8 | `4x4xbatch64 (native batch layout)` | - | 0.179 ± 0.000 | 0.176 ± 0.000 | 0.227 ± 0.000 | 0.214 ± 0.001 | - | - |
| batched | `batched_svd` | f64 | 8 | `8x8xbatch1024 (native batch layout)` | - | 1.009 ± 0.001 | 1.006 ± 0.001 | 12.162 ± 0.013 | 2.809 ± 0.034 | - | - |
| batched | `batched_svd` | f64 | 8 | `8x8xbatch16 (native batch layout)` | - | 0.131 ± 0.000 | 0.128 ± 0.000 | 0.195 ± 0.000 | 0.173 ± 0.000 | - | - |
| batched | `batched_svd` | f64 | 8 | `8x8xbatch256 (native batch layout)` | - | 0.260 ± 0.000 | 0.259 ± 0.000 | 3.047 ± 0.003 | 0.581 ± 0.044 | - | - |
| batched | `batched_svd` | f64 | 8 | `8x8xbatch64 (native batch layout)` | - | 0.072 ± 0.000 | 0.072 ± 0.000 | 0.763 ± 0.002 | 0.465 ± 0.004 | - | - |
| batched | `grad_sum_batched_matmul_backward` | f64 | 8 | `16x16xbatch1024 (native batch layout)` | - | 0.223 ± 0.001 | 0.125 ± 0.001 | 6.176 ± 0.043 | 1.983 ± 0.066 | - | - |
| batched | `grad_sum_batched_matmul_backward` | f64 | 8 | `16x16xbatch16 (native batch layout)` | - | 0.037 ± 0.001 | 0.023 ± 0.000 | 0.169 ± 0.001 | 0.034 ± 0.001 | - | - |
| batched | `grad_sum_batched_matmul_backward` | f64 | 8 | `16x16xbatch256 (native batch layout)` | - | 0.087 ± 0.000 | 0.053 ± 0.000 | 1.662 ± 0.023 | 0.487 ± 0.004 | - | - |
| batched | `grad_sum_batched_matmul_backward` | f64 | 8 | `16x16xbatch64 (native batch layout)` | - | 0.047 ± 0.000 | 0.030 ± 0.000 | 0.455 ± 0.003 | 0.122 ± 0.004 | - | - |
| batched | `grad_sum_batched_matmul_backward` | f64 | 8 | `2x2xbatch1024 (native batch layout)` | - | 0.025 ± 0.001 | 0.014 ± 0.000 | 0.126 ± 0.000 | 0.016 ± 0.000 | - | - |
| batched | `grad_sum_batched_matmul_backward` | f64 | 8 | `2x2xbatch16 (native batch layout)` | - | 0.024 ± 0.000 | 0.010 ± 0.000 | 0.069 ± 0.000 | 0.008 ± 0.000 | - | - |
| batched | `grad_sum_batched_matmul_backward` | f64 | 8 | `2x2xbatch256 (native batch layout)` | - | 0.020 ± 0.000 | 0.010 ± 0.000 | 0.083 ± 0.000 | 0.014 ± 0.000 | - | - |
| batched | `grad_sum_batched_matmul_backward` | f64 | 8 | `2x2xbatch64 (native batch layout)` | - | 0.019 ± 0.001 | 0.009 ± 0.000 | 0.071 ± 0.000 | 0.010 ± 0.000 | - | - |
| batched | `grad_sum_batched_matmul_backward` | f64 | 8 | `4x4xbatch1024 (native batch layout)` | - | 0.051 ± 0.001 | 0.032 ± 0.000 | 0.174 ± 0.001 | 0.530 ± 0.000 | - | - |
| batched | `grad_sum_batched_matmul_backward` | f64 | 8 | `4x4xbatch16 (native batch layout)` | - | 0.021 ± 0.001 | 0.010 ± 0.000 | 0.072 ± 0.000 | 0.013 ± 0.000 | - | - |
| batched | `grad_sum_batched_matmul_backward` | f64 | 8 | `4x4xbatch256 (native batch layout)` | - | 0.034 ± 0.000 | 0.026 ± 0.000 | 0.143 ± 0.000 | 0.136 ± 0.001 | - | - |
| batched | `grad_sum_batched_matmul_backward` | f64 | 8 | `4x4xbatch64 (native batch layout)` | - | 0.022 ± 0.000 | 0.013 ± 0.000 | 0.087 ± 0.000 | 0.038 ± 0.000 | - | - |
| batched | `grad_sum_batched_matmul_backward` | f64 | 8 | `8x8xbatch1024 (native batch layout)` | - | 0.117 ± 0.001 | 0.084 ± 0.000 | 4.916 ± 0.007 | 0.870 ± 0.008 | - | - |
| batched | `grad_sum_batched_matmul_backward` | f64 | 8 | `8x8xbatch16 (native batch layout)` | - | 0.026 ± 0.000 | 0.015 ± 0.000 | 0.144 ± 0.000 | 0.016 ± 0.001 | - | - |
| batched | `grad_sum_batched_matmul_backward` | f64 | 8 | `8x8xbatch256 (native batch layout)` | - | 0.056 ± 0.001 | 0.037 ± 0.000 | 1.287 ± 0.006 | 0.210 ± 0.000 | - | - |
| batched | `grad_sum_batched_matmul_backward` | f64 | 8 | `8x8xbatch64 (native batch layout)` | - | 0.039 ± 0.000 | 0.028 ± 0.000 | 0.362 ± 0.001 | 0.057 ± 0.000 | - | - |
| batched | `grad_sum_batched_solve_backward` | f64 | 8 | `16x16xbatch1024 (native batch layout),rhs=1` | - | 0.447 ± 0.009 | 1.120 ± 0.002 | 0.938 ± 0.008 | 2.614 ± 0.518 | - | - |
| batched | `grad_sum_batched_solve_backward` | f64 | 8 | `16x16xbatch16 (native batch layout),rhs=1` | - | 0.063 ± 0.000 | 0.120 ± 0.000 | 0.082 ± 0.000 | 0.063 ± 0.001 | - | - |
| batched | `grad_sum_batched_solve_backward` | f64 | 8 | `16x16xbatch256 (native batch layout),rhs=1` | - | 0.143 ± 0.001 | 0.311 ± 0.001 | 0.349 ± 0.002 | 0.669 ± 0.024 | - | - |
| batched | `grad_sum_batched_solve_backward` | f64 | 8 | `16x16xbatch64 (native batch layout),rhs=1` | - | 0.089 ± 0.001 | 0.160 ± 0.001 | 0.167 ± 0.001 | 0.216 ± 0.006 | - | - |
| batched | `grad_sum_batched_solve_backward` | f64 | 8 | `2x2xbatch1024 (native batch layout),rhs=1` | - | 0.307 ± 0.003 | 0.598 ± 0.000 | 0.134 ± 0.000 | 0.469 ± 0.001 | - | - |
| batched | `grad_sum_batched_solve_backward` | f64 | 8 | `2x2xbatch16 (native batch layout),rhs=1` | - | 0.044 ± 0.001 | 0.050 ± 0.000 | 0.052 ± 0.000 | 0.019 ± 0.000 | - | - |
| batched | `grad_sum_batched_solve_backward` | f64 | 8 | `2x2xbatch256 (native batch layout),rhs=1` | - | 0.096 ± 0.001 | 0.170 ± 0.000 | 0.073 ± 0.000 | 0.123 ± 0.001 | - | - |
| batched | `grad_sum_batched_solve_backward` | f64 | 8 | `2x2xbatch64 (native batch layout),rhs=1` | - | 0.044 ± 0.000 | 0.063 ± 0.000 | 0.056 ± 0.000 | 0.037 ± 0.000 | - | - |
| batched | `grad_sum_batched_solve_backward` | f64 | 8 | `4x4xbatch1024 (native batch layout),rhs=1` | - | 0.242 ± 0.001 | 0.392 ± 0.000 | 0.211 ± 0.001 | 0.661 ± 0.001 | - | - |
| batched | `grad_sum_batched_solve_backward` | f64 | 8 | `4x4xbatch16 (native batch layout),rhs=1` | - | 0.037 ± 0.000 | 0.045 ± 0.000 | 0.057 ± 0.004 | 0.017 ± 0.001 | - | - |
| batched | `grad_sum_batched_solve_backward` | f64 | 8 | `4x4xbatch256 (native batch layout),rhs=1` | - | 0.117 ± 0.001 | 0.230 ± 0.000 | 0.093 ± 0.000 | 0.173 ± 0.001 | - | - |
| batched | `grad_sum_batched_solve_backward` | f64 | 8 | `4x4xbatch64 (native batch layout),rhs=1` | - | 0.049 ± 0.001 | 0.078 ± 0.000 | 0.062 ± 0.000 | 0.050 ± 0.000 | - | - |
| batched | `grad_sum_batched_solve_backward` | f64 | 8 | `8x8xbatch1024 (native batch layout),rhs=1` | - | 0.203 ± 0.002 | 0.448 ± 0.002 | 0.535 ± 0.003 | 1.176 ± 0.059 | - | - |
| batched | `grad_sum_batched_solve_backward` | f64 | 8 | `8x8xbatch16 (native batch layout),rhs=1` | - | 0.043 ± 0.001 | 0.063 ± 0.000 | 0.062 ± 0.000 | 0.027 ± 0.000 | - | - |
| batched | `grad_sum_batched_solve_backward` | f64 | 8 | `8x8xbatch256 (native batch layout),rhs=1` | - | 0.139 ± 0.002 | 0.244 ± 0.001 | 0.218 ± 0.000 | 0.309 ± 0.000 | - | - |
| batched | `grad_sum_batched_solve_backward` | f64 | 8 | `8x8xbatch64 (native batch layout),rhs=1` | - | 0.083 ± 0.000 | 0.166 ± 0.001 | 0.093 ± 0.001 | 0.087 ± 0.001 | - | - |
| large | `eigh` | f64 | 8 | `1024x1024` | - | 21.471 ± 0.061 | 21.501 ± 0.062 | 87.930 ± 36.244 | 149.865 ± 37.822 | - | - |
| large | `eigh` | f64 | 8 | `128x128` | - | 0.611 ± 0.002 | 0.612 ± 0.001 | 1.020 ± 0.017 | 1.179 ± 0.017 | - | - |
| large | `eigh` | f64 | 8 | `256x256` | - | 2.648 ± 0.007 | 2.657 ± 0.014 | 3.548 ± 0.074 | 5.297 ± 0.091 | - | - |
| large | `eigh` | f64 | 8 | `512x512` | - | 4.465 ± 0.013 | 4.488 ± 0.009 | 12.589 ± 0.199 | 25.309 ± 0.707 | - | - |
| large | `eigh` | f64 | 8 | `64x64` | - | 0.183 ± 0.001 | 0.177 ± 0.000 | 0.187 ± 0.000 | 0.296 ± 0.000 | - | - |
| large | `grad_sum_eigh_jvp` | f64 | 8 | `1024x1024` | - | 27.004 ± 0.078 | 55.104 ± 0.961 | 90.075 ± 0.656 | 104.775 ± 9.180 | - | - |
| large | `grad_sum_eigh_jvp` | f64 | 8 | `256x256` | - | 2.827 ± 0.009 | 4.924 ± 0.010 | 4.368 ± 0.077 | 5.687 ± 0.103 | - | - |
| large | `grad_sum_eigh_jvp` | f64 | 8 | `512x512` | - | 5.325 ± 0.017 | 12.331 ± 0.085 | 13.815 ± 0.065 | 25.461 ± 0.932 | - | - |
| large | `grad_sum_eigh_vjp` | f64 | 8 | `1024x1024` | - | 26.772 ± 0.179 | 54.417 ± 0.807 | 65.796 ± 0.554 | 109.183 ± 4.997 | - | - |
| large | `grad_sum_eigh_vjp` | f64 | 8 | `256x256` | - | 2.820 ± 0.014 | 4.935 ± 0.010 | 3.907 ± 0.020 | 5.753 ± 0.500 | - | - |
| large | `grad_sum_eigh_vjp` | f64 | 8 | `512x512` | - | 5.228 ± 0.007 | 12.249 ± 0.024 | 11.074 ± 0.318 | 25.308 ± 1.042 | - | - |
| large | `grad_sum_lu_jvp` | f64 | 8 | `1024x1024` | - | 59.526 ± 1.172 | 29.388 ± 0.107 | 109.838 ± 1.243 | 42.881 ± 3.520 | - | - |
| large | `grad_sum_lu_jvp` | f64 | 8 | `256x256` | - | 1.684 ± 0.014 | 1.378 ± 0.005 | 3.601 ± 0.089 | 1.358 ± 0.075 | - | - |
| large | `grad_sum_lu_jvp` | f64 | 8 | `512x512` | - | 10.892 ± 0.166 | 5.443 ± 0.045 | 17.465 ± 0.165 | 7.110 ± 0.394 | - | - |
| large | `grad_sum_lu_vjp` | f64 | 8 | `1024x1024` | - | 60.987 ± 0.303 | 33.557 ± 0.170 | 54.269 ± 1.426 | 41.146 ± 2.059 | - | - |
| large | `grad_sum_lu_vjp` | f64 | 8 | `256x256` | - | 1.654 ± 0.006 | 1.365 ± 0.011 | 1.870 ± 0.015 | 1.501 ± 0.113 | - | - |
| large | `grad_sum_lu_vjp` | f64 | 8 | `512x512` | - | 10.734 ± 0.113 | 5.752 ± 0.063 | 7.588 ± 0.046 | 7.638 ± 0.264 | - | - |
| large | `grad_sum_matmul` | f64 | 8 | `1024x1024` | - | 3.194 ± 0.009 | 3.190 ± 0.008 | 10.095 ± 0.047 | 7.998 ± 0.203 | - | - |
| large | `grad_sum_matmul` | f64 | 8 | `128x128` | - | 0.017 ± 0.000 | 0.017 ± 0.000 | 0.033 ± 0.000 | 0.087 ± 0.011 | - | - |
| large | `grad_sum_matmul` | f64 | 8 | `256x256` | - | 0.067 ± 0.000 | 0.067 ± 0.001 | 0.153 ± 0.001 | 0.264 ± 0.094 | - | - |
| large | `grad_sum_matmul` | f64 | 8 | `512x512` | - | 0.441 ± 0.004 | 0.438 ± 0.007 | 1.693 ± 0.012 | 1.250 ± 0.096 | - | - |
| large | `grad_sum_matmul` | f64 | 8 | `64x64` | - | 0.010 ± 0.000 | 0.010 ± 0.000 | 0.021 ± 0.012 | 0.036 ± 0.002 | - | - |
| large | `grad_sum_matmul_backward` | f64 | 8 | `1024x1024` | - | 12.373 ± 0.110 | 12.365 ± 0.287 | 26.771 ± 0.699 | 21.637 ± 0.704 | - | - |
| large | `grad_sum_matmul_backward` | f64 | 8 | `128x128` | - | 0.070 ± 0.001 | 0.047 ± 0.000 | 0.121 ± 0.001 | 0.141 ± 0.004 | - | - |
| large | `grad_sum_matmul_backward` | f64 | 8 | `256x256` | - | 0.249 ± 0.004 | 0.197 ± 0.000 | 0.482 ± 0.003 | 0.511 ± 0.079 | - | - |
| large | `grad_sum_matmul_backward` | f64 | 8 | `512x512` | - | 1.759 ± 0.029 | 1.609 ± 0.059 | 4.378 ± 0.030 | 3.130 ± 0.232 | - | - |
| large | `grad_sum_matmul_backward` | f64 | 8 | `64x64` | - | 0.040 ± 0.001 | 0.027 ± 0.000 | 0.054 ± 0.000 | 0.052 ± 0.001 | - | - |
| large | `grad_sum_qr_jvp` | f64 | 8 | `1024x1024` | - | 63.433 ± 5.036 | 40.574 ± 0.270 | 80.733 ± 0.546 | 85.258 ± 5.614 | - | - |
| large | `grad_sum_qr_jvp` | f64 | 8 | `256x256` | - | 1.829 ± 0.007 | 1.753 ± 0.004 | 2.848 ± 0.041 | 2.973 ± 0.204 | - | - |
| large | `grad_sum_qr_jvp` | f64 | 8 | `512x512` | - | 10.107 ± 0.068 | 7.533 ± 0.021 | 13.997 ± 0.736 | 16.749 ± 1.553 | - | - |
| large | `grad_sum_qr_vjp` | f64 | 8 | `1024x1024` | - | 63.033 ± 3.881 | 40.461 ± 0.288 | 80.082 ± 0.811 | 86.195 ± 5.398 | - | - |
| large | `grad_sum_qr_vjp` | f64 | 8 | `256x256` | - | 1.828 ± 0.012 | 1.764 ± 0.006 | 3.022 ± 0.029 | 3.278 ± 0.312 | - | - |
| large | `grad_sum_qr_vjp` | f64 | 8 | `512x512` | - | 10.147 ± 0.063 | 7.471 ± 0.140 | 15.269 ± 0.059 | 17.429 ± 2.357 | - | - |
| large | `grad_sum_solve_backward` | f64 | 8 | `1024x1024,rhs=1` | - | 3.081 ± 0.099 | 8.761 ± 0.020 | 6.673 ± 0.066 | 8.222 ± 3.960 | - | - |
| large | `grad_sum_solve_backward` | f64 | 8 | `128x128,rhs=1` | - | 0.101 ± 0.002 | 0.215 ± 0.001 | 0.171 ± 0.001 | 0.127 ± 0.001 | - | - |
| large | `grad_sum_solve_backward` | f64 | 8 | `256x256,rhs=1` | - | 0.243 ± 0.004 | 0.634 ± 0.002 | 0.561 ± 0.013 | 0.716 ± 0.121 | - | - |
| large | `grad_sum_solve_backward` | f64 | 8 | `512x512,rhs=1` | - | 0.749 ± 0.005 | 2.056 ± 0.005 | 1.808 ± 0.021 | 2.369 ± 0.200 | - | - |
| large | `grad_sum_solve_backward` | f64 | 8 | `64x64,rhs=1` | - | 0.051 ± 0.002 | 0.092 ± 0.001 | 0.074 ± 0.000 | 0.043 ± 0.002 | - | - |
| large | `grad_sum_solve_jvp` | f64 | 8 | `1024x1024,rhs=1` | - | 3.106 ± 0.009 | 5.892 ± 0.008 | 5.582 ± 0.016 | 7.230 ± 0.410 | - | - |
| large | `grad_sum_solve_jvp` | f64 | 8 | `256x256,rhs=1` | - | 0.242 ± 0.002 | 0.422 ± 0.001 | 0.645 ± 0.014 | 0.579 ± 0.010 | - | - |
| large | `grad_sum_solve_jvp` | f64 | 8 | `512x512,rhs=1` | - | 0.766 ± 0.006 | 1.436 ± 0.030 | 1.618 ± 0.084 | 2.013 ± 0.110 | - | - |
| large | `grad_sum_solve_vjp` | f64 | 8 | `1024x1024,rhs=1` | - | 2.924 ± 0.013 | 5.653 ± 0.015 | 9.138 ± 0.032 | 6.654 ± 0.294 | - | - |
| large | `grad_sum_solve_vjp` | f64 | 8 | `256x256,rhs=1` | - | 0.246 ± 0.001 | 0.424 ± 0.002 | 0.590 ± 0.019 | 0.575 ± 0.023 | - | - |
| large | `grad_sum_solve_vjp` | f64 | 8 | `512x512,rhs=1` | - | 0.757 ± 0.005 | 1.422 ± 0.016 | 2.202 ± 0.557 | 2.158 ± 0.049 | - | - |
| large | `grad_sum_svd_s_backward` | f64 | 8 | `1024x1024` | - | 95.835 ± 0.155 | 163.056 ± 0.511 | 224.973 ± 7.200 | 349.803 ± 7.515 | - | - |
| large | `grad_sum_svd_s_backward` | f64 | 8 | `128x128` | - | 1.488 ± 0.007 | 2.397 ± 0.007 | 2.022 ± 0.006 | 2.699 ± 0.678 | - | - |
| large | `grad_sum_svd_s_backward` | f64 | 8 | `256x256` | - | 7.295 ± 0.058 | 11.945 ± 0.078 | 9.240 ± 0.029 | 13.308 ± 2.785 | - | - |
| large | `grad_sum_svd_s_backward` | f64 | 8 | `512x512` | - | 18.336 ± 0.083 | 34.069 ± 0.037 | 49.020 ± 0.071 | 76.427 ± 2.946 | - | - |
| large | `grad_sum_svd_s_backward` | f64 | 8 | `64x64` | - | 0.403 ± 0.003 | 0.614 ± 0.001 | 0.526 ± 0.002 | 0.514 ± 0.002 | - | - |
| large | `grad_sum_svd_s_jvp` | f64 | 8 | `1024x1024` | - | 98.538 ± 0.762 | 151.259 ± 1.248 | 240.097 ± 1.494 | 342.477 ± 5.616 | - | - |
| large | `grad_sum_svd_s_jvp` | f64 | 8 | `256x256` | - | 7.258 ± 0.021 | 11.944 ± 0.040 | 12.148 ± 0.050 | 11.501 ± 1.130 | - | - |
| large | `grad_sum_svd_s_jvp` | f64 | 8 | `512x512` | - | 18.649 ± 0.106 | 34.455 ± 0.088 | 49.650 ± 0.507 | 76.292 ± 2.784 | - | - |
| large | `grad_sum_svd_s_vjp` | f64 | 8 | `1024x1024` | - | 95.877 ± 0.344 | 162.734 ± 0.452 | 228.764 ± 12.905 | 340.909 ± 6.574 | - | - |
| large | `grad_sum_svd_s_vjp` | f64 | 8 | `256x256` | - | 7.299 ± 0.026 | 12.028 ± 0.024 | 11.330 ± 0.033 | 11.336 ± 1.126 | - | - |
| large | `grad_sum_svd_s_vjp` | f64 | 8 | `512x512` | - | 18.323 ± 0.040 | 34.129 ± 0.045 | 53.530 ± 0.741 | 76.836 ± 4.356 | - | - |
| large | `matmul` | f64 | 8 | `1024x1024` | - | 3.169 ± 0.004 | 3.176 ± 0.009 | 9.344 ± 0.026 | 7.208 ± 0.735 | - | - |
| large | `matmul` | f64 | 8 | `128x128` | - | 0.014 ± 0.000 | 0.014 ± 0.000 | 0.037 ± 0.001 | 0.050 ± 0.005 | - | - |
| large | `matmul` | f64 | 8 | `256x256` | - | 0.060 ± 0.001 | 0.058 ± 0.000 | 0.166 ± 0.002 | 0.218 ± 0.015 | - | - |
| large | `matmul` | f64 | 8 | `512x512` | - | 0.426 ± 0.006 | 0.420 ± 0.004 | 1.744 ± 0.012 | 1.105 ± 0.049 | - | - |
| large | `matmul_rect` | f64 | 8 | `1024x256 * 256x1024` | - | 0.808 ± 0.006 | 0.811 ± 0.004 | 2.375 ± 0.006 | 1.951 ± 0.101 | - | - |
| large | `matmul_rect` | f64 | 8 | `256x1024 * 1024x256` | - | 0.223 ± 0.002 | 0.222 ± 0.001 | 0.533 ± 0.003 | 0.628 ± 0.033 | - | - |
| large | `qr` | f64 | 8 | `1024x1024` | - | 8.723 ± 0.026 | 8.868 ± 0.016 | 32.791 ± 0.053 | 54.480 ± 4.545 | - | - |
| large | `qr` | f64 | 8 | `128x128` | - | 0.206 ± 0.002 | 0.206 ± 0.001 | 0.292 ± 0.001 | 0.573 ± 0.026 | - | - |
| large | `qr` | f64 | 8 | `256x256` | - | 0.591 ± 0.005 | 0.572 ± 0.003 | 1.216 ± 0.002 | 2.379 ± 0.386 | - | - |
| large | `qr` | f64 | 8 | `512x512` | - | 1.961 ± 0.004 | 1.933 ± 0.005 | 7.018 ± 0.010 | 13.069 ± 1.049 | - | - |
| large | `qr` | f64 | 8 | `64x64` | - | 0.055 ± 0.000 | 0.054 ± 0.000 | 0.106 ± 0.000 | 0.077 ± 0.001 | - | - |
| large | `solve` | f64 | 8 | `1024x1024,rhs=1` | - | 2.986 ± 0.008 | 2.703 ± 0.008 | 5.650 ± 0.047 | 60.256 ± 60.143 | - | - |
| large | `solve` | f64 | 8 | `1024x1024,rhs=16` | - | 3.221 ± 0.008 | 2.881 ± 0.007 | 5.988 ± 0.041 | 15.962 ± 19.825 | - | - |
| large | `solve` | f64 | 8 | `1024x1024,rhs=64` | - | 3.806 ± 0.008 | 3.270 ± 0.019 | 7.436 ± 0.101 | 56.456 ± 59.525 | - | - |
| large | `solve` | f64 | 8 | `128x128,rhs=1` | - | 0.069 ± 0.001 | 0.062 ± 0.000 | 0.117 ± 0.000 | 0.107 ± 0.001 | - | - |
| large | `solve` | f64 | 8 | `128x128,rhs=16` | - | 0.085 ± 0.001 | 0.075 ± 0.001 | 0.143 ± 0.002 | 0.187 ± 1.651 | - | - |
| large | `solve` | f64 | 8 | `128x128,rhs=64` | - | 0.136 ± 0.001 | 0.101 ± 0.002 | 0.165 ± 0.002 | 0.239 ± 0.028 | - | - |
| large | `solve` | f64 | 8 | `256x256,rhs=1` | - | 0.222 ± 0.003 | 0.197 ± 0.001 | 0.423 ± 0.005 | 0.683 ± 0.145 | - | - |
| large | `solve` | f64 | 8 | `256x256,rhs=16` | - | 0.257 ± 0.002 | 0.220 ± 0.003 | 0.481 ± 0.011 | 0.752 ± 0.026 | - | - |
| large | `solve` | f64 | 8 | `256x256,rhs=64` | - | 0.391 ± 0.003 | 0.299 ± 0.006 | 0.557 ± 0.006 | 0.798 ± 0.014 | - | - |
| large | `solve` | f64 | 8 | `512x512,rhs=1` | - | 0.755 ± 0.003 | 0.621 ± 0.004 | 1.521 ± 0.019 | 2.324 ± 0.062 | - | - |
| large | `solve` | f64 | 8 | `512x512,rhs=16` | - | 0.866 ± 0.005 | 0.694 ± 0.004 | 1.617 ± 0.012 | 2.448 ± 0.029 | - | - |
| large | `solve` | f64 | 8 | `512x512,rhs=64` | - | 1.133 ± 0.003 | 0.856 ± 0.003 | 2.287 ± 0.039 | 2.556 ± 0.046 | - | - |
| large | `solve` | f64 | 8 | `64x64,rhs=1` | - | 0.029 ± 0.000 | 0.023 ± 0.000 | 0.035 ± 0.000 | 0.033 ± 0.006 | - | - |
| large | `solve` | f64 | 8 | `64x64,rhs=16` | - | 0.032 ± 0.000 | 0.026 ± 0.000 | 0.045 ± 0.000 | 0.063 ± 0.001 | - | - |
| large | `solve` | f64 | 8 | `64x64,rhs=64` | - | 0.056 ± 0.000 | 0.036 ± 0.000 | 0.052 ± 0.001 | 0.083 ± 0.003 | - | - |
| large | `svd` | f64 | 8 | `1024x1024` | - | 89.353 ± 0.698 | 80.033 ± 0.251 | 186.524 ± 1.251 | 288.410 ± 1.973 | - | - |
| large | `svd` | f64 | 8 | `128x128` | - | 1.442 ± 0.005 | 1.430 ± 0.004 | 1.874 ± 0.006 | 2.132 ± 0.021 | - | - |
| large | `svd` | f64 | 8 | `256x256` | - | 7.063 ± 0.033 | 7.119 ± 0.024 | 8.774 ± 0.024 | 10.233 ± 1.380 | - | - |
| large | `svd` | f64 | 8 | `512x512` | - | 17.229 ± 0.024 | 17.173 ± 0.042 | 41.031 ± 1.646 | 68.717 ± 2.764 | - | - |
| large | `svd` | f64 | 8 | `64x64` | - | 0.369 ± 0.004 | 0.363 ± 0.001 | 0.466 ± 0.001 | 0.499 ± 0.077 | - | - |
| small | `eigh` | f64 | 8 | `16x16` | - | 0.025 ± 0.000 | 0.021 ± 0.000 | 0.023 ± 0.000 | 0.030 ± 0.000 | - | - |
| small | `eigh` | f64 | 8 | `2x2` | - | 0.006 ± 0.000 | 0.004 ± 0.000 | 0.005 ± 0.000 | 0.007 ± 0.000 | - | - |
| small | `eigh` | f64 | 8 | `32x32` | - | 0.064 ± 0.000 | 0.060 ± 0.000 | 0.075 ± 0.000 | 0.083 ± 0.001 | - | - |
| small | `eigh` | f64 | 8 | `4x4` | - | 0.009 ± 0.000 | 0.005 ± 0.000 | 0.007 ± 0.000 | 0.009 ± 0.000 | - | - |
| small | `eigh` | f64 | 8 | `8x8` | - | 0.013 ± 0.000 | 0.009 ± 0.000 | 0.011 ± 0.000 | 0.013 ± 0.000 | - | - |
| small | `einsum_ij_jk_ik` | f64 | 8 | `16x16` | - | 0.003 ± 0.000 | 0.007 ± 0.000 | 0.010 ± 0.000 | 0.098 ± 0.004 | - | - |
| small | `einsum_ij_jk_ik` | f64 | 8 | `2x2` | - | 0.003 ± 0.000 | 0.006 ± 0.000 | 0.009 ± 0.000 | 0.093 ± 0.000 | - | - |
| small | `einsum_ij_jk_ik` | f64 | 8 | `32x32` | - | 0.007 ± 0.000 | 0.011 ± 0.000 | 0.013 ± 0.000 | 0.097 ± 0.001 | - | - |
| small | `einsum_ij_jk_ik` | f64 | 8 | `4x4` | - | 0.003 ± 0.000 | 0.006 ± 0.000 | 0.009 ± 0.000 | 0.094 ± 0.001 | - | - |
| small | `einsum_ij_jk_ik` | f64 | 8 | `8x8` | - | 0.003 ± 0.000 | 0.006 ± 0.000 | 0.010 ± 0.000 | 0.101 ± 0.001 | - | - |
| small | `grad_sum_eigh_jvp` | f64 | 8 | `16x16` | - | 0.065 ± 0.000 | 0.051 ± 0.000 | 0.105 ± 0.001 | 0.028 ± 0.000 | - | - |
| small | `grad_sum_eigh_jvp` | f64 | 8 | `2x2` | - | 0.047 ± 0.000 | 0.023 ± 0.000 | 0.081 ± 0.001 | 0.008 ± 0.000 | - | - |
| small | `grad_sum_eigh_jvp` | f64 | 8 | `32x32` | - | 0.113 ± 0.001 | 0.127 ± 0.001 | 0.173 ± 0.003 | 0.090 ± 0.002 | - | - |
| small | `grad_sum_eigh_jvp` | f64 | 8 | `4x4` | - | 0.050 ± 0.000 | 0.025 ± 0.000 | 0.083 ± 0.002 | 0.010 ± 0.000 | - | - |
| small | `grad_sum_eigh_jvp` | f64 | 8 | `8x8` | - | 0.055 ± 0.000 | 0.031 ± 0.000 | 0.087 ± 0.002 | 0.011 ± 0.000 | - | - |
| small | `grad_sum_eigh_vjp` | f64 | 8 | `16x16` | - | 0.062 ± 0.000 | 0.050 ± 0.000 | 0.089 ± 0.000 | 0.029 ± 0.000 | - | - |
| small | `grad_sum_eigh_vjp` | f64 | 8 | `2x2` | - | 0.044 ± 0.000 | 0.021 ± 0.000 | 0.068 ± 0.000 | 0.008 ± 0.000 | - | - |
| small | `grad_sum_eigh_vjp` | f64 | 8 | `32x32` | - | 0.109 ± 0.001 | 0.126 ± 0.001 | 0.150 ± 0.001 | 0.089 ± 0.001 | - | - |
| small | `grad_sum_eigh_vjp` | f64 | 8 | `4x4` | - | 0.047 ± 0.000 | 0.023 ± 0.000 | 0.070 ± 0.001 | 0.011 ± 0.000 | - | - |
| small | `grad_sum_eigh_vjp` | f64 | 8 | `8x8` | - | 0.051 ± 0.000 | 0.030 ± 0.000 | 0.074 ± 0.000 | 0.011 ± 0.000 | - | - |
| small | `grad_sum_lu_jvp` | f64 | 8 | `16x16` | - | 0.146 ± 0.000 | 0.035 ± 0.000 | 0.150 ± 0.002 | 0.014 ± 0.000 | - | - |
| small | `grad_sum_lu_jvp` | f64 | 8 | `2x2` | - | 0.150 ± 0.001 | 0.028 ± 0.000 | 0.137 ± 0.002 | 0.009 ± 0.000 | - | - |
| small | `grad_sum_lu_jvp` | f64 | 8 | `32x32` | - | 0.197 ± 0.002 | 0.062 ± 0.000 | 0.228 ± 0.003 | 0.034 ± 0.001 | - | - |
| small | `grad_sum_lu_jvp` | f64 | 8 | `4x4` | - | 0.149 ± 0.000 | 0.028 ± 0.000 | 0.137 ± 0.002 | 0.010 ± 0.000 | - | - |
| small | `grad_sum_lu_jvp` | f64 | 8 | `8x8` | - | 0.161 ± 0.000 | 0.030 ± 0.000 | 0.139 ± 0.002 | 0.015 ± 0.000 | - | - |
| small | `grad_sum_lu_vjp` | f64 | 8 | `16x16` | - | 0.144 ± 0.000 | 0.033 ± 0.000 | 0.117 ± 0.001 | 0.013 ± 0.000 | - | - |
| small | `grad_sum_lu_vjp` | f64 | 8 | `2x2` | - | 0.153 ± 0.000 | 0.026 ± 0.000 | 0.109 ± 0.001 | 0.009 ± 0.000 | - | - |
| small | `grad_sum_lu_vjp` | f64 | 8 | `32x32` | - | 0.193 ± 0.002 | 0.061 ± 0.000 | 0.148 ± 0.001 | 0.036 ± 0.001 | - | - |
| small | `grad_sum_lu_vjp` | f64 | 8 | `4x4` | - | 0.150 ± 0.000 | 0.026 ± 0.000 | 0.110 ± 0.001 | 0.010 ± 0.000 | - | - |
| small | `grad_sum_lu_vjp` | f64 | 8 | `8x8` | - | 0.161 ± 0.000 | 0.029 ± 0.000 | 0.111 ± 0.001 | 0.014 ± 0.000 | - | - |
| small | `grad_sum_matmul_backward` | f64 | 8 | `16x16` | - | 0.022 ± 0.000 | 0.009 ± 0.000 | 0.031 ± 0.000 | 0.013 ± 0.000 | - | - |
| small | `grad_sum_matmul_backward` | f64 | 8 | `2x2` | - | 0.024 ± 0.000 | 0.008 ± 0.000 | 0.027 ± 0.000 | 0.008 ± 0.001 | - | - |
| small | `grad_sum_matmul_backward` | f64 | 8 | `32x32` | - | 0.033 ± 0.001 | 0.021 ± 0.000 | 0.057 ± 0.021 | 0.013 ± 0.001 | - | - |
| small | `grad_sum_matmul_backward` | f64 | 8 | `4x4` | - | 0.023 ± 0.000 | 0.008 ± 0.000 | 0.029 ± 0.000 | 0.009 ± 0.001 | - | - |
| small | `grad_sum_matmul_backward` | f64 | 8 | `8x8` | - | 0.024 ± 0.000 | 0.009 ± 0.000 | 0.028 ± 0.000 | 0.009 ± 0.001 | - | - |
| small | `grad_sum_qr_jvp` | f64 | 8 | `16x16` | - | 0.159 ± 0.000 | 0.046 ± 0.000 | 0.108 ± 0.002 | 0.013 ± 0.000 | - | - |
| small | `grad_sum_qr_jvp` | f64 | 8 | `2x2` | - | 0.163 ± 0.000 | 0.035 ± 0.000 | 0.096 ± 0.001 | 0.009 ± 0.000 | - | - |
| small | `grad_sum_qr_jvp` | f64 | 8 | `32x32` | - | 0.217 ± 0.002 | 0.084 ± 0.001 | 0.142 ± 0.001 | 0.045 ± 0.004 | - | - |
| small | `grad_sum_qr_jvp` | f64 | 8 | `4x4` | - | 0.163 ± 0.001 | 0.036 ± 0.000 | 0.098 ± 0.001 | 0.011 ± 0.000 | - | - |
| small | `grad_sum_qr_jvp` | f64 | 8 | `8x8` | - | 0.172 ± 0.001 | 0.039 ± 0.000 | 0.098 ± 0.001 | 0.013 ± 0.000 | - | - |
| small | `grad_sum_qr_vjp` | f64 | 8 | `16x16` | - | 0.159 ± 0.000 | 0.045 ± 0.000 | 0.110 ± 0.001 | 0.012 ± 0.000 | - | - |
| small | `grad_sum_qr_vjp` | f64 | 8 | `2x2` | - | 0.167 ± 0.000 | 0.035 ± 0.000 | 0.098 ± 0.001 | 0.009 ± 0.000 | - | - |
| small | `grad_sum_qr_vjp` | f64 | 8 | `32x32` | - | 0.220 ± 0.007 | 0.085 ± 0.001 | 0.157 ± 0.003 | 0.045 ± 0.001 | - | - |
| small | `grad_sum_qr_vjp` | f64 | 8 | `4x4` | - | 0.164 ± 0.000 | 0.036 ± 0.000 | 0.100 ± 0.001 | 0.010 ± 0.000 | - | - |
| small | `grad_sum_qr_vjp` | f64 | 8 | `8x8` | - | 0.172 ± 0.000 | 0.039 ± 0.000 | 0.101 ± 0.001 | 0.012 ± 0.000 | - | - |
| small | `grad_sum_solve_backward` | f64 | 8 | `16x16,rhs=1` | - | 0.051 ± 0.001 | 0.032 ± 0.000 | 0.048 ± 0.000 | 0.015 ± 0.000 | - | - |
| small | `grad_sum_solve_backward` | f64 | 8 | `2x2,rhs=1` | - | 0.039 ± 0.001 | 0.026 ± 0.000 | 0.044 ± 0.000 | 0.011 ± 0.000 | - | - |
| small | `grad_sum_solve_backward` | f64 | 8 | `32x32,rhs=1` | - | 0.054 ± 0.001 | 0.042 ± 0.000 | 0.054 ± 0.000 | 0.015 ± 0.001 | - | - |
| small | `grad_sum_solve_backward` | f64 | 8 | `4x4,rhs=1` | - | 0.045 ± 0.000 | 0.026 ± 0.000 | 0.045 ± 0.000 | 0.011 ± 0.000 | - | - |
| small | `grad_sum_solve_backward` | f64 | 8 | `8x8,rhs=1` | - | 0.050 ± 0.000 | 0.028 ± 0.000 | 0.046 ± 0.000 | 0.012 ± 0.000 | - | - |
| small | `grad_sum_solve_jvp` | f64 | 8 | `16x16,rhs=1` | - | 0.041 ± 0.000 | 0.022 ± 0.000 | 0.223 ± 0.001 | 0.012 ± 0.000 | - | - |
| small | `grad_sum_solve_jvp` | f64 | 8 | `2x2,rhs=1` | - | 0.030 ± 0.000 | 0.018 ± 0.000 | 0.216 ± 0.001 | 0.009 ± 0.000 | - | - |
| small | `grad_sum_solve_jvp` | f64 | 8 | `32x32,rhs=1` | - | 0.044 ± 0.000 | 0.028 ± 0.000 | 0.233 ± 0.001 | 0.013 ± 0.000 | - | - |
| small | `grad_sum_solve_jvp` | f64 | 8 | `4x4,rhs=1` | - | 0.035 ± 0.000 | 0.019 ± 0.000 | 0.216 ± 0.001 | 0.009 ± 0.000 | - | - |
| small | `grad_sum_solve_jvp` | f64 | 8 | `8x8,rhs=1` | - | 0.040 ± 0.000 | 0.019 ± 0.000 | 0.215 ± 0.001 | 0.010 ± 0.000 | - | - |
| small | `grad_sum_solve_vjp` | f64 | 8 | `16x16,rhs=1` | - | 0.044 ± 0.000 | 0.021 ± 0.000 | 0.097 ± 0.001 | 0.013 ± 0.000 | - | - |
| small | `grad_sum_solve_vjp` | f64 | 8 | `2x2,rhs=1` | - | 0.033 ± 0.000 | 0.018 ± 0.000 | 0.093 ± 0.001 | 0.010 ± 0.000 | - | - |
| small | `grad_sum_solve_vjp` | f64 | 8 | `32x32,rhs=1` | - | 0.047 ± 0.001 | 0.028 ± 0.000 | 0.112 ± 0.000 | 0.014 ± 0.000 | - | - |
| small | `grad_sum_solve_vjp` | f64 | 8 | `4x4,rhs=1` | - | 0.039 ± 0.000 | 0.017 ± 0.000 | 0.092 ± 0.001 | 0.010 ± 0.000 | - | - |
| small | `grad_sum_solve_vjp` | f64 | 8 | `8x8,rhs=1` | - | 0.044 ± 0.000 | 0.019 ± 0.000 | 0.093 ± 0.001 | 0.011 ± 0.000 | - | - |
| small | `grad_sum_svd_s_backward` | f64 | 8 | `16x16` | - | 0.066 ± 0.001 | 0.057 ± 0.000 | 0.072 ± 0.000 | 0.047 ± 0.001 | - | - |
| small | `grad_sum_svd_s_backward` | f64 | 8 | `2x2` | - | 0.037 ± 0.001 | 0.015 ± 0.000 | 0.031 ± 0.000 | 0.009 ± 0.000 | - | - |
| small | `grad_sum_svd_s_backward` | f64 | 8 | `32x32` | - | 0.156 ± 0.003 | 0.185 ± 0.003 | 0.179 ± 0.000 | 0.136 ± 0.001 | - | - |
| small | `grad_sum_svd_s_backward` | f64 | 8 | `4x4` | - | 0.041 ± 0.001 | 0.018 ± 0.000 | 0.035 ± 0.000 | 0.012 ± 0.000 | - | - |
| small | `grad_sum_svd_s_backward` | f64 | 8 | `8x8` | - | 0.047 ± 0.001 | 0.028 ± 0.000 | 0.044 ± 0.001 | 0.015 ± 0.000 | - | - |
| small | `grad_sum_svd_s_jvp` | f64 | 8 | `16x16` | - | 0.064 ± 0.000 | 0.058 ± 0.000 | 0.174 ± 0.003 | 0.046 ± 0.000 | - | - |
| small | `grad_sum_svd_s_jvp` | f64 | 8 | `2x2` | - | 0.034 ± 0.000 | 0.016 ± 0.000 | 0.123 ± 0.002 | 0.009 ± 0.000 | - | - |
| small | `grad_sum_svd_s_jvp` | f64 | 8 | `32x32` | - | 0.153 ± 0.004 | 0.184 ± 0.003 | 0.298 ± 0.004 | 0.135 ± 0.001 | - | - |
| small | `grad_sum_svd_s_jvp` | f64 | 8 | `4x4` | - | 0.039 ± 0.000 | 0.020 ± 0.000 | 0.126 ± 0.001 | 0.012 ± 0.000 | - | - |
| small | `grad_sum_svd_s_jvp` | f64 | 8 | `8x8` | - | 0.045 ± 0.000 | 0.029 ± 0.000 | 0.138 ± 0.001 | 0.015 ± 0.000 | - | - |
| small | `grad_sum_svd_s_vjp` | f64 | 8 | `16x16` | - | 0.052 ± 0.000 | 0.057 ± 0.000 | 0.119 ± 0.000 | 0.046 ± 0.000 | - | - |
| small | `grad_sum_svd_s_vjp` | f64 | 8 | `2x2` | - | 0.026 ± 0.000 | 0.015 ± 0.000 | 0.076 ± 0.001 | 0.010 ± 0.000 | - | - |
| small | `grad_sum_svd_s_vjp` | f64 | 8 | `32x32` | - | 0.140 ± 0.001 | 0.183 ± 0.001 | 0.229 ± 0.003 | 0.135 ± 0.001 | - | - |
| small | `grad_sum_svd_s_vjp` | f64 | 8 | `4x4` | - | 0.028 ± 0.000 | 0.018 ± 0.000 | 0.079 ± 0.001 | 0.012 ± 0.000 | - | - |
| small | `grad_sum_svd_s_vjp` | f64 | 8 | `8x8` | - | 0.035 ± 0.000 | 0.028 ± 0.000 | 0.089 ± 0.001 | 0.015 ± 0.000 | - | - |
| small | `matmul` | f64 | 8 | `16x16` | - | 0.002 ± 0.000 | 0.003 ± 0.000 | 0.002 ± 0.000 | 0.006 ± 0.000 | - | - |
| small | `matmul` | f64 | 8 | `2x2` | - | 0.002 ± 0.000 | 0.003 ± 0.000 | 0.002 ± 0.000 | 0.005 ± 0.000 | - | - |
| small | `matmul` | f64 | 8 | `32x32` | - | 0.007 ± 0.000 | 0.007 ± 0.000 | 0.005 ± 0.000 | 0.007 ± 0.000 | - | - |
| small | `matmul` | f64 | 8 | `4x4` | - | 0.002 ± 0.000 | 0.003 ± 0.000 | 0.002 ± 0.000 | 0.006 ± 0.000 | - | - |
| small | `matmul` | f64 | 8 | `64x64` | - | 0.008 ± 0.000 | 0.008 ± 0.000 | 0.014 ± 0.000 | 0.021 ± 0.002 | - | - |
| small | `matmul` | f64 | 8 | `8x8` | - | 0.003 ± 0.000 | 0.003 ± 0.000 | 0.002 ± 0.000 | 0.007 ± 0.000 | - | - |
| small | `qr` | f64 | 8 | `16x16` | - | 0.009 ± 0.000 | 0.007 ± 0.000 | 0.010 ± 0.000 | 0.013 ± 0.000 | - | - |
| small | `qr` | f64 | 8 | `2x2` | - | 0.006 ± 0.000 | 0.004 ± 0.000 | 0.005 ± 0.000 | 0.007 ± 0.000 | - | - |
| small | `qr` | f64 | 8 | `32x32` | - | 0.018 ± 0.000 | 0.016 ± 0.000 | 0.023 ± 0.000 | 0.024 ± 0.000 | - | - |
| small | `qr` | f64 | 8 | `4x4` | - | 0.007 ± 0.000 | 0.004 ± 0.000 | 0.005 ± 0.000 | 0.008 ± 0.000 | - | - |
| small | `qr` | f64 | 8 | `8x8` | - | 0.008 ± 0.000 | 0.005 ± 0.000 | 0.006 ± 0.000 | 0.009 ± 0.000 | - | - |
| small | `solve` | f64 | 8 | `16x16,rhs=1` | - | 0.009 ± 0.000 | 0.006 ± 0.000 | 0.013 ± 0.000 | 0.009 ± 0.000 | - | - |
| small | `solve` | f64 | 8 | `16x16,rhs=4` | - | 0.009 ± 0.000 | 0.006 ± 0.000 | 0.014 ± 0.000 | 0.009 ± 0.000 | - | - |
| small | `solve` | f64 | 8 | `2x2,rhs=1` | - | 0.006 ± 0.000 | 0.004 ± 0.000 | 0.012 ± 0.000 | 0.006 ± 0.000 | - | - |
| small | `solve` | f64 | 8 | `2x2,rhs=4` | - | 0.005 ± 0.000 | 0.004 ± 0.000 | 0.012 ± 0.000 | 0.006 ± 0.000 | - | - |
| small | `solve` | f64 | 8 | `32x32,rhs=1` | - | 0.012 ± 0.000 | 0.009 ± 0.000 | 0.019 ± 0.000 | 0.009 ± 0.000 | - | - |
| small | `solve` | f64 | 8 | `32x32,rhs=4` | - | 0.011 ± 0.000 | 0.009 ± 0.000 | 0.021 ± 0.000 | 0.011 ± 0.001 | - | - |
| small | `solve` | f64 | 8 | `4x4,rhs=1` | - | 0.008 ± 0.000 | 0.005 ± 0.000 | 0.012 ± 0.000 | 0.006 ± 0.000 | - | - |
| small | `solve` | f64 | 8 | `4x4,rhs=4` | - | 0.006 ± 0.000 | 0.005 ± 0.000 | 0.012 ± 0.000 | 0.007 ± 0.000 | - | - |
| small | `solve` | f64 | 8 | `8x8,rhs=1` | - | 0.008 ± 0.000 | 0.005 ± 0.000 | 0.012 ± 0.000 | 0.007 ± 0.000 | - | - |
| small | `solve` | f64 | 8 | `8x8,rhs=4` | - | 0.007 ± 0.000 | 0.005 ± 0.000 | 0.012 ± 0.000 | 0.007 ± 0.000 | - | - |
| small | `svd` | f64 | 8 | `16x16` | - | 0.035 ± 0.000 | 0.031 ± 0.000 | 0.044 ± 0.000 | 0.048 ± 0.000 | - | - |
| small | `svd` | f64 | 8 | `2x2` | - | 0.008 ± 0.000 | 0.005 ± 0.000 | 0.007 ± 0.000 | 0.010 ± 0.000 | - | - |
| small | `svd` | f64 | 8 | `32x32` | - | 0.114 ± 0.006 | 0.107 ± 0.000 | 0.147 ± 0.000 | 0.134 ± 0.000 | - | - |
| small | `svd` | f64 | 8 | `4x4` | - | 0.012 ± 0.000 | 0.007 ± 0.000 | 0.010 ± 0.000 | 0.012 ± 0.000 | - | - |
| small | `svd` | f64 | 8 | `8x8` | - | 0.017 ± 0.000 | 0.012 ± 0.000 | 0.017 ± 0.000 | 0.019 ± 0.000 | - | - |

## Cross-Backend Spread Audit

Rows with a successful cell more than 10x faster than the slowest successful cell are flagged for operation-specific review. This cross-backend spread check is a warning, not a correctness verdict.

- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=8, shape=`16x16xbatch1024 (native batch layout)`): `tenferro-eager` is 24.1x faster than the slowest successful cell (`jax-cpu`, 0.801 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=8, shape=`16x16xbatch1024 (native batch layout)`): `tenferro-trace` is 23.4x faster than the slowest successful cell (`jax-cpu`, 0.801 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=8, shape=`16x16xbatch16 (native batch layout)`): `tenferro-eager` is 14.9x faster than the slowest successful cell (`jax-cpu`, 0.097 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=8, shape=`16x16xbatch16 (native batch layout)`): `tenferro-trace` is 13.2x faster than the slowest successful cell (`jax-cpu`, 0.097 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=8, shape=`16x16xbatch256 (native batch layout)`): `tenferro-eager` is 12.5x faster than the slowest successful cell (`jax-cpu`, 0.166 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=8, shape=`16x16xbatch256 (native batch layout)`): `tenferro-trace` is 12.2x faster than the slowest successful cell (`jax-cpu`, 0.166 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=8, shape=`16x16xbatch64 (native batch layout)`): `tenferro-eager` is 12.7x faster than the slowest successful cell (`jax-cpu`, 0.100 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=8, shape=`16x16xbatch64 (native batch layout)`): `tenferro-trace` is 11.5x faster than the slowest successful cell (`jax-cpu`, 0.100 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=8, shape=`2x2xbatch1024 (native batch layout)`): `tenferro-eager` is 29.7x faster than the slowest successful cell (`jax-cpu`, 0.097 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=8, shape=`2x2xbatch1024 (native batch layout)`): `tenferro-trace` is 25.3x faster than the slowest successful cell (`jax-cpu`, 0.097 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=8, shape=`2x2xbatch16 (native batch layout)`): `tenferro-eager` is 37.1x faster than the slowest successful cell (`jax-cpu`, 0.093 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=8, shape=`2x2xbatch16 (native batch layout)`): `tenferro-trace` is 31.0x faster than the slowest successful cell (`jax-cpu`, 0.093 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=8, shape=`2x2xbatch256 (native batch layout)`): `tenferro-eager` is 43.5x faster than the slowest successful cell (`jax-cpu`, 0.096 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=8, shape=`2x2xbatch256 (native batch layout)`): `tenferro-trace` is 32.5x faster than the slowest successful cell (`jax-cpu`, 0.096 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=8, shape=`2x2xbatch64 (native batch layout)`): `tenferro-eager` is 49.3x faster than the slowest successful cell (`jax-cpu`, 0.095 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=8, shape=`2x2xbatch64 (native batch layout)`): `tenferro-trace` is 34.8x faster than the slowest successful cell (`jax-cpu`, 0.095 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=8, shape=`4x4xbatch1024 (native batch layout)`): `tenferro-eager` is 21.7x faster than the slowest successful cell (`jax-cpu`, 0.182 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=8, shape=`4x4xbatch1024 (native batch layout)`): `tenferro-trace` is 19.7x faster than the slowest successful cell (`jax-cpu`, 0.182 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=8, shape=`4x4xbatch16 (native batch layout)`): `tenferro-eager` is 39.7x faster than the slowest successful cell (`jax-cpu`, 0.096 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=8, shape=`4x4xbatch16 (native batch layout)`): `tenferro-trace` is 31.7x faster than the slowest successful cell (`jax-cpu`, 0.096 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=8, shape=`4x4xbatch256 (native batch layout)`): `tenferro-eager` is 15.6x faster than the slowest successful cell (`jax-cpu`, 0.096 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=8, shape=`4x4xbatch256 (native batch layout)`): `tenferro-trace` is 12.8x faster than the slowest successful cell (`jax-cpu`, 0.096 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=8, shape=`4x4xbatch64 (native batch layout)`): `tenferro-eager` is 31.8x faster than the slowest successful cell (`jax-cpu`, 0.095 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=8, shape=`4x4xbatch64 (native batch layout)`): `tenferro-trace` is 24.1x faster than the slowest successful cell (`jax-cpu`, 0.095 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=8, shape=`8x8xbatch1024 (native batch layout)`): `tenferro-eager` is 13.0x faster than the slowest successful cell (`jax-cpu`, 0.295 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=8, shape=`8x8xbatch1024 (native batch layout)`): `tenferro-trace` is 12.8x faster than the slowest successful cell (`jax-cpu`, 0.295 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=8, shape=`8x8xbatch16 (native batch layout)`): `tenferro-eager` is 23.9x faster than the slowest successful cell (`jax-cpu`, 0.097 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=8, shape=`8x8xbatch16 (native batch layout)`): `tenferro-trace` is 20.1x faster than the slowest successful cell (`jax-cpu`, 0.097 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=8, shape=`8x8xbatch64 (native batch layout)`): `tenferro-eager` is 12.6x faster than the slowest successful cell (`jax-cpu`, 0.097 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=8, shape=`8x8xbatch64 (native batch layout)`): `tenferro-trace` is 11.2x faster than the slowest successful cell (`jax-cpu`, 0.097 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_svd` (f64, threads=8, shape=`16x16xbatch1024 (native batch layout)`): `tenferro-eager` is 11.6x faster than the slowest successful cell (`pytorch-cpu`, 39.891 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_svd` (f64, threads=8, shape=`16x16xbatch1024 (native batch layout)`): `tenferro-trace` is 11.6x faster than the slowest successful cell (`pytorch-cpu`, 39.891 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_svd` (f64, threads=8, shape=`16x16xbatch256 (native batch layout)`): `tenferro-eager` is 11.6x faster than the slowest successful cell (`pytorch-cpu`, 10.029 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_svd` (f64, threads=8, shape=`16x16xbatch256 (native batch layout)`): `tenferro-trace` is 11.6x faster than the slowest successful cell (`pytorch-cpu`, 10.029 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_svd` (f64, threads=8, shape=`16x16xbatch64 (native batch layout)`): `tenferro-eager` is 11.1x faster than the slowest successful cell (`pytorch-cpu`, 2.497 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_svd` (f64, threads=8, shape=`16x16xbatch64 (native batch layout)`): `tenferro-trace` is 11.0x faster than the slowest successful cell (`pytorch-cpu`, 2.497 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_svd` (f64, threads=8, shape=`8x8xbatch1024 (native batch layout)`): `tenferro-eager` is 12.1x faster than the slowest successful cell (`pytorch-cpu`, 12.162 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_svd` (f64, threads=8, shape=`8x8xbatch1024 (native batch layout)`): `tenferro-trace` is 12.1x faster than the slowest successful cell (`pytorch-cpu`, 12.162 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_svd` (f64, threads=8, shape=`8x8xbatch256 (native batch layout)`): `tenferro-eager` is 11.7x faster than the slowest successful cell (`pytorch-cpu`, 3.047 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_svd` (f64, threads=8, shape=`8x8xbatch256 (native batch layout)`): `tenferro-trace` is 11.8x faster than the slowest successful cell (`pytorch-cpu`, 3.047 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_svd` (f64, threads=8, shape=`8x8xbatch64 (native batch layout)`): `tenferro-eager` is 10.6x faster than the slowest successful cell (`pytorch-cpu`, 0.763 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_svd` (f64, threads=8, shape=`8x8xbatch64 (native batch layout)`): `tenferro-trace` is 10.6x faster than the slowest successful cell (`pytorch-cpu`, 0.763 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/grad_sum_batched_matmul_backward` (f64, threads=8, shape=`16x16xbatch1024 (native batch layout)`): `tenferro-eager` is 27.7x faster than the slowest successful cell (`pytorch-cpu`, 6.176 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/grad_sum_batched_matmul_backward` (f64, threads=8, shape=`16x16xbatch1024 (native batch layout)`): `tenferro-trace` is 49.6x faster than the slowest successful cell (`pytorch-cpu`, 6.176 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/grad_sum_batched_matmul_backward` (f64, threads=8, shape=`16x16xbatch256 (native batch layout)`): `tenferro-eager` is 19.1x faster than the slowest successful cell (`pytorch-cpu`, 1.662 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/grad_sum_batched_matmul_backward` (f64, threads=8, shape=`16x16xbatch256 (native batch layout)`): `tenferro-trace` is 31.3x faster than the slowest successful cell (`pytorch-cpu`, 1.662 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/grad_sum_batched_matmul_backward` (f64, threads=8, shape=`16x16xbatch64 (native batch layout)`): `tenferro-trace` is 15.1x faster than the slowest successful cell (`pytorch-cpu`, 0.455 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/grad_sum_batched_matmul_backward` (f64, threads=8, shape=`4x4xbatch1024 (native batch layout)`): `tenferro-eager` is 10.4x faster than the slowest successful cell (`jax-cpu`, 0.530 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/grad_sum_batched_matmul_backward` (f64, threads=8, shape=`4x4xbatch1024 (native batch layout)`): `tenferro-trace` is 16.5x faster than the slowest successful cell (`jax-cpu`, 0.530 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/grad_sum_batched_matmul_backward` (f64, threads=8, shape=`8x8xbatch1024 (native batch layout)`): `tenferro-eager` is 41.8x faster than the slowest successful cell (`pytorch-cpu`, 4.916 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/grad_sum_batched_matmul_backward` (f64, threads=8, shape=`8x8xbatch1024 (native batch layout)`): `tenferro-trace` is 58.2x faster than the slowest successful cell (`pytorch-cpu`, 4.916 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/grad_sum_batched_matmul_backward` (f64, threads=8, shape=`8x8xbatch256 (native batch layout)`): `tenferro-eager` is 23.1x faster than the slowest successful cell (`pytorch-cpu`, 1.287 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/grad_sum_batched_matmul_backward` (f64, threads=8, shape=`8x8xbatch256 (native batch layout)`): `tenferro-trace` is 34.6x faster than the slowest successful cell (`pytorch-cpu`, 1.287 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/grad_sum_batched_matmul_backward` (f64, threads=8, shape=`8x8xbatch64 (native batch layout)`): `tenferro-trace` is 13.1x faster than the slowest successful cell (`pytorch-cpu`, 0.362 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `large/solve` (f64, threads=8, shape=`1024x1024,rhs=1`): `pytorch-cpu` is 10.7x faster than the slowest successful cell (`jax-cpu`, 60.256 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `large/solve` (f64, threads=8, shape=`1024x1024,rhs=1`): `tenferro-eager` is 20.2x faster than the slowest successful cell (`jax-cpu`, 60.256 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `large/solve` (f64, threads=8, shape=`1024x1024,rhs=1`): `tenferro-trace` is 22.3x faster than the slowest successful cell (`jax-cpu`, 60.256 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `large/solve` (f64, threads=8, shape=`1024x1024,rhs=64`): `tenferro-eager` is 14.8x faster than the slowest successful cell (`jax-cpu`, 56.456 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `large/solve` (f64, threads=8, shape=`1024x1024,rhs=64`): `tenferro-trace` is 17.3x faster than the slowest successful cell (`jax-cpu`, 56.456 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/einsum_ij_jk_ik` (f64, threads=8, shape=`16x16`): `tenferro-eager` is 36.5x faster than the slowest successful cell (`jax-cpu`, 0.098 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/einsum_ij_jk_ik` (f64, threads=8, shape=`16x16`): `tenferro-trace` is 14.6x faster than the slowest successful cell (`jax-cpu`, 0.098 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/einsum_ij_jk_ik` (f64, threads=8, shape=`2x2`): `tenferro-eager` is 31.9x faster than the slowest successful cell (`jax-cpu`, 0.093 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/einsum_ij_jk_ik` (f64, threads=8, shape=`2x2`): `tenferro-trace` is 14.4x faster than the slowest successful cell (`jax-cpu`, 0.093 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/einsum_ij_jk_ik` (f64, threads=8, shape=`32x32`): `tenferro-eager` is 13.0x faster than the slowest successful cell (`jax-cpu`, 0.097 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/einsum_ij_jk_ik` (f64, threads=8, shape=`4x4`): `tenferro-eager` is 31.9x faster than the slowest successful cell (`jax-cpu`, 0.094 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/einsum_ij_jk_ik` (f64, threads=8, shape=`4x4`): `tenferro-trace` is 14.7x faster than the slowest successful cell (`jax-cpu`, 0.094 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/einsum_ij_jk_ik` (f64, threads=8, shape=`8x8`): `pytorch-cpu` is 10.1x faster than the slowest successful cell (`jax-cpu`, 0.101 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/einsum_ij_jk_ik` (f64, threads=8, shape=`8x8`): `tenferro-eager` is 32.3x faster than the slowest successful cell (`jax-cpu`, 0.101 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/einsum_ij_jk_ik` (f64, threads=8, shape=`8x8`): `tenferro-trace` is 15.6x faster than the slowest successful cell (`jax-cpu`, 0.101 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_lu_jvp` (f64, threads=8, shape=`16x16`): `jax-cpu` is 10.9x faster than the slowest successful cell (`pytorch-cpu`, 0.150 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_lu_jvp` (f64, threads=8, shape=`2x2`): `jax-cpu` is 15.9x faster than the slowest successful cell (`tenferro-eager`, 0.150 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_lu_jvp` (f64, threads=8, shape=`4x4`): `jax-cpu` is 14.5x faster than the slowest successful cell (`tenferro-eager`, 0.149 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_lu_jvp` (f64, threads=8, shape=`8x8`): `jax-cpu` is 11.1x faster than the slowest successful cell (`tenferro-eager`, 0.161 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_lu_vjp` (f64, threads=8, shape=`16x16`): `jax-cpu` is 11.2x faster than the slowest successful cell (`tenferro-eager`, 0.144 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_lu_vjp` (f64, threads=8, shape=`2x2`): `jax-cpu` is 16.5x faster than the slowest successful cell (`tenferro-eager`, 0.153 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_lu_vjp` (f64, threads=8, shape=`4x4`): `jax-cpu` is 14.4x faster than the slowest successful cell (`tenferro-eager`, 0.150 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_lu_vjp` (f64, threads=8, shape=`8x8`): `jax-cpu` is 11.6x faster than the slowest successful cell (`tenferro-eager`, 0.161 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_qr_jvp` (f64, threads=8, shape=`16x16`): `jax-cpu` is 12.1x faster than the slowest successful cell (`tenferro-eager`, 0.159 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_qr_jvp` (f64, threads=8, shape=`2x2`): `jax-cpu` is 17.9x faster than the slowest successful cell (`tenferro-eager`, 0.163 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_qr_jvp` (f64, threads=8, shape=`4x4`): `jax-cpu` is 15.5x faster than the slowest successful cell (`tenferro-eager`, 0.163 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_qr_jvp` (f64, threads=8, shape=`8x8`): `jax-cpu` is 12.8x faster than the slowest successful cell (`tenferro-eager`, 0.172 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_qr_vjp` (f64, threads=8, shape=`16x16`): `jax-cpu` is 13.1x faster than the slowest successful cell (`tenferro-eager`, 0.159 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_qr_vjp` (f64, threads=8, shape=`2x2`): `jax-cpu` is 19.2x faster than the slowest successful cell (`tenferro-eager`, 0.167 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_qr_vjp` (f64, threads=8, shape=`4x4`): `jax-cpu` is 16.3x faster than the slowest successful cell (`tenferro-eager`, 0.164 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_qr_vjp` (f64, threads=8, shape=`8x8`): `jax-cpu` is 14.6x faster than the slowest successful cell (`tenferro-eager`, 0.172 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_solve_jvp` (f64, threads=8, shape=`16x16,rhs=1`): `jax-cpu` is 18.7x faster than the slowest successful cell (`pytorch-cpu`, 0.223 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_solve_jvp` (f64, threads=8, shape=`16x16,rhs=1`): `tenferro-trace` is 10.3x faster than the slowest successful cell (`pytorch-cpu`, 0.223 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_solve_jvp` (f64, threads=8, shape=`2x2,rhs=1`): `jax-cpu` is 23.9x faster than the slowest successful cell (`pytorch-cpu`, 0.216 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_solve_jvp` (f64, threads=8, shape=`2x2,rhs=1`): `tenferro-trace` is 11.7x faster than the slowest successful cell (`pytorch-cpu`, 0.216 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_solve_jvp` (f64, threads=8, shape=`32x32,rhs=1`): `jax-cpu` is 18.6x faster than the slowest successful cell (`pytorch-cpu`, 0.233 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_solve_jvp` (f64, threads=8, shape=`4x4,rhs=1`): `jax-cpu` is 23.5x faster than the slowest successful cell (`pytorch-cpu`, 0.216 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_solve_jvp` (f64, threads=8, shape=`4x4,rhs=1`): `tenferro-trace` is 11.7x faster than the slowest successful cell (`pytorch-cpu`, 0.216 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_solve_jvp` (f64, threads=8, shape=`8x8,rhs=1`): `jax-cpu` is 21.7x faster than the slowest successful cell (`pytorch-cpu`, 0.215 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_solve_jvp` (f64, threads=8, shape=`8x8,rhs=1`): `tenferro-trace` is 11.0x faster than the slowest successful cell (`pytorch-cpu`, 0.215 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_svd_s_jvp` (f64, threads=8, shape=`2x2`): `jax-cpu` is 13.4x faster than the slowest successful cell (`pytorch-cpu`, 0.123 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_svd_s_jvp` (f64, threads=8, shape=`4x4`): `jax-cpu` is 10.5x faster than the slowest successful cell (`pytorch-cpu`, 0.126 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.

## Physical Bound Audit

This independent check derives minimum logical bytes from dtype and shape for materializing public API operations, plus conservative operation FLOPs for reductions, Frobenius norms, matrix products, triangular solves, and recognized dense linalg families. Decorated shapes (`->`, `rhs=`, and `+`) are parsed explicitly. Operations whose touched region cannot be inferred conservatively from the reported shape are left unmodeled. It assumes at most 100 GB/s and 50 GFLOP/s per requested CPU thread, capped at 1000 GB/s and 3200 GFLOP/s. A cell more than 10x faster than the resulting lower bound is flagged. These deliberately generous ceilings are a sanity screen, not a performance gate.

No cell exceeded the conservative physical bound by more than 10x.
