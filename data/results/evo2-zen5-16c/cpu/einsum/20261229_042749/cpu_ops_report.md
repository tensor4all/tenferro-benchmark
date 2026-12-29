# CPU Benchmark Results

- Suite: `cpu/cpu_ops`
- Target profile: `evo2-zen5-16c`
- Suite file: `benchmarks/cpu/einsum.yaml`
- Run metadata: `data/results/evo2-zen5-16c/cpu/einsum/20261229_042749/run.yaml`
- Timestamp: `2026-12-28T19:27:49.936811+00:00`

Latest run: `./scripts/run_all.sh 4`.

This file is generated from one CPU ops run under `data/results/evo2-zen5-16c/cpu/einsum/20261229_042749`.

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

## Tenferro CPU BLAS Backend

- tenferro-rs features: `native`

## Python Backend Providers

- PyTorch: BLAS provider `mkl`, version `2.12.0+cpu`, BLAS_INFO `mkl`, LAPACK_INFO `mkl`
  - linked BLAS/LAPACK libs: `/home/shinaoka/work/evo2-weekly-2026-12-28/checkout/.venv/lib/python3.12/site-packages/torch/lib/libgomp.so.1`
- JAX: dot backend `xla_cpu`, version `0.10.1`, jaxlib `0.10.1`, default backend `cpu`, LAPACK provider `none_detected`

## Threads: 4

- CSV: `data/results/evo2-zen5-16c/cpu/einsum/20261229_042749/cpu_ops_t4_20261229_042749.csv`

## CPU Benchmark Items

Small rows use time/memory-bounded batches, normalized per operation. Tenferro eager/trace share a CPU execution scope outside timing. Eager primal and backward rows reuse a borrowed session entered before sampling. A backward row times the forward pass plus `EagerTensor::backward` run through that session's engine, one operation per sample; its gradients are checked against scalar references before timing, and accumulated gradients are cleared after every sample, outside timing. Raw JSONL records contain batch durations and operation counts.

Median ± IQR (ms). Missing backends are shown as `-`.

| suite | benchmark | dtype | threads | shape | tenferro-rs direct API (ms) | tenferro-rs eager mode (ms) | tenferro-rs trace mode (ms) | PyTorch Python (ms) | JAX Python (XLA CPU) (ms) | Julia (Base/LinearAlgebra) (ms) | Julia (Strided.jl) (ms) |
|---|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|
| batched | `batched_eigh` | f64 | 4 | `16x16xbatch1024 (native batch layout)` | - | 4.833 ± 0.006 | 4.852 ± 0.008 | 18.088 ± 0.022 | 6.432 ± 5.339 | - | - |
| batched | `batched_eigh` | f64 | 4 | `16x16xbatch16 (native batch layout)` | - | 0.081 ± 0.000 | 0.081 ± 0.000 | 0.272 ± 0.001 | 0.245 ± 0.004 | - | - |
| batched | `batched_eigh` | f64 | 4 | `16x16xbatch256 (native batch layout)` | - | 1.204 ± 0.001 | 1.206 ± 0.002 | 4.544 ± 0.008 | 2.676 ± 0.654 | - | - |
| batched | `batched_eigh` | f64 | 4 | `16x16xbatch64 (native batch layout)` | - | 0.305 ± 0.001 | 0.304 ± 0.000 | 1.117 ± 0.001 | 0.461 ± 0.022 | - | - |
| batched | `batched_eigh` | f64 | 4 | `2x2xbatch1024 (native batch layout)` | - | 0.419 ± 0.001 | 0.413 ± 0.000 | 0.334 ± 0.000 | 0.282 ± 0.001 | - | - |
| batched | `batched_eigh` | f64 | 4 | `2x2xbatch16 (native batch layout)` | - | 0.013 ± 0.000 | 0.011 ± 0.000 | 0.011 ± 0.000 | 0.011 ± 0.000 | - | - |
| batched | `batched_eigh` | f64 | 4 | `2x2xbatch256 (native batch layout)` | - | 0.108 ± 0.000 | 0.106 ± 0.000 | 0.088 ± 0.000 | 0.073 ± 0.001 | - | - |
| batched | `batched_eigh` | f64 | 4 | `2x2xbatch64 (native batch layout)` | - | 0.030 ± 0.000 | 0.029 ± 0.000 | 0.026 ± 0.000 | 0.019 ± 0.000 | - | - |
| batched | `batched_eigh` | f64 | 4 | `4x4xbatch1024 (native batch layout)` | - | 0.475 ± 0.000 | 0.478 ± 0.001 | 1.734 ± 0.002 | 1.121 ± 0.008 | - | - |
| batched | `batched_eigh` | f64 | 4 | `4x4xbatch16 (native batch layout)` | - | 0.034 ± 0.000 | 0.033 ± 0.000 | 0.033 ± 0.000 | 0.034 ± 0.000 | - | - |
| batched | `batched_eigh` | f64 | 4 | `4x4xbatch256 (native batch layout)` | - | 0.467 ± 0.000 | 0.469 ± 0.001 | 0.437 ± 0.000 | 0.432 ± 0.001 | - | - |
| batched | `batched_eigh` | f64 | 4 | `4x4xbatch64 (native batch layout)` | - | 0.120 ± 0.000 | 0.120 ± 0.000 | 0.113 ± 0.000 | 0.111 ± 0.001 | - | - |
| batched | `batched_eigh` | f64 | 4 | `8x8xbatch1024 (native batch layout)` | - | 1.354 ± 0.001 | 1.358 ± 0.001 | 5.248 ± 0.006 | 2.686 ± 0.564 | - | - |
| batched | `batched_eigh` | f64 | 4 | `8x8xbatch16 (native batch layout)` | - | 0.086 ± 0.000 | 0.085 ± 0.000 | 0.087 ± 0.000 | 0.097 ± 0.001 | - | - |
| batched | `batched_eigh` | f64 | 4 | `8x8xbatch256 (native batch layout)` | - | 0.344 ± 0.000 | 0.343 ± 0.001 | 1.317 ± 0.001 | 0.575 ± 0.050 | - | - |
| batched | `batched_eigh` | f64 | 4 | `8x8xbatch64 (native batch layout)` | - | 0.091 ± 0.000 | 0.091 ± 0.000 | 0.332 ± 0.000 | 0.372 ± 0.000 | - | - |
| batched | `batched_matmul_ikb_kjb_ijb` | f64 | 4 | `16x16xbatch1024 (native batch layout)` | - | 0.063 ± 0.001 | 0.064 ± 0.000 | 0.200 ± 0.005 | 0.851 ± 0.016 | - | - |
| batched | `batched_matmul_ikb_kjb_ijb` | f64 | 4 | `16x16xbatch16 (native batch layout)` | - | 0.007 ± 0.000 | 0.007 ± 0.000 | 0.014 ± 0.000 | 0.098 ± 0.001 | - | - |
| batched | `batched_matmul_ikb_kjb_ijb` | f64 | 4 | `16x16xbatch256 (native batch layout)` | - | 0.020 ± 0.000 | 0.020 ± 0.000 | 0.054 ± 0.001 | 0.167 ± 0.002 | - | - |
| batched | `batched_matmul_ikb_kjb_ijb` | f64 | 4 | `16x16xbatch64 (native batch layout)` | - | 0.009 ± 0.000 | 0.010 ± 0.000 | 0.023 ± 0.000 | 0.102 ± 0.001 | - | - |
| batched | `batched_matmul_ikb_kjb_ijb` | f64 | 4 | `2x2xbatch1024 (native batch layout)` | - | 0.003 ± 0.000 | 0.004 ± 0.000 | 0.029 ± 0.000 | 0.097 ± 0.001 | - | - |
| batched | `batched_matmul_ikb_kjb_ijb` | f64 | 4 | `2x2xbatch16 (native batch layout)` | - | 0.003 ± 0.000 | 0.003 ± 0.000 | 0.010 ± 0.000 | 0.095 ± 0.001 | - | - |
| batched | `batched_matmul_ikb_kjb_ijb` | f64 | 4 | `2x2xbatch256 (native batch layout)` | - | 0.002 ± 0.000 | 0.003 ± 0.000 | 0.015 ± 0.000 | 0.097 ± 0.001 | - | - |
| batched | `batched_matmul_ikb_kjb_ijb` | f64 | 4 | `2x2xbatch64 (native batch layout)` | - | 0.002 ± 0.000 | 0.003 ± 0.000 | 0.011 ± 0.000 | 0.095 ± 0.000 | - | - |
| batched | `batched_matmul_ikb_kjb_ijb` | f64 | 4 | `4x4xbatch1024 (native batch layout)` | - | 0.010 ± 0.001 | 0.011 ± 0.000 | 0.043 ± 0.000 | 0.179 ± 0.000 | - | - |
| batched | `batched_matmul_ikb_kjb_ijb` | f64 | 4 | `4x4xbatch16 (native batch layout)` | - | 0.002 ± 0.000 | 0.003 ± 0.000 | 0.011 ± 0.000 | 0.097 ± 0.001 | - | - |
| batched | `batched_matmul_ikb_kjb_ijb` | f64 | 4 | `4x4xbatch256 (native batch layout)` | - | 0.006 ± 0.000 | 0.007 ± 0.000 | 0.035 ± 0.000 | 0.098 ± 0.000 | - | - |
| batched | `batched_matmul_ikb_kjb_ijb` | f64 | 4 | `4x4xbatch64 (native batch layout)` | - | 0.003 ± 0.000 | 0.004 ± 0.000 | 0.016 ± 0.000 | 0.097 ± 0.001 | - | - |
| batched | `batched_matmul_ikb_kjb_ijb` | f64 | 4 | `8x8xbatch1024 (native batch layout)` | - | 0.039 ± 0.000 | 0.038 ± 0.000 | 0.052 ± 0.000 | 0.293 ± 0.001 | - | - |
| batched | `batched_matmul_ikb_kjb_ijb` | f64 | 4 | `8x8xbatch16 (native batch layout)` | - | 0.004 ± 0.000 | 0.005 ± 0.000 | 0.012 ± 0.000 | 0.098 ± 0.001 | - | - |
| batched | `batched_matmul_ikb_kjb_ijb` | f64 | 4 | `8x8xbatch256 (native batch layout)` | - | 0.014 ± 0.000 | 0.015 ± 0.000 | 0.022 ± 0.000 | 0.103 ± 0.001 | - | - |
| batched | `batched_matmul_ikb_kjb_ijb` | f64 | 4 | `8x8xbatch64 (native batch layout)` | - | 0.008 ± 0.000 | 0.008 ± 0.000 | 0.014 ± 0.000 | 0.098 ± 0.000 | - | - |
| batched | `batched_qr` | f64 | 4 | `16x16xbatch1024 (native batch layout)` | - | 0.952 ± 0.004 | 0.953 ± 0.003 | 3.670 ± 0.030 | 2.825 ± 0.706 | - | - |
| batched | `batched_qr` | f64 | 4 | `16x16xbatch16 (native batch layout)` | - | 0.023 ± 0.000 | 0.022 ± 0.000 | 0.063 ± 0.000 | 0.089 ± 0.000 | - | - |
| batched | `batched_qr` | f64 | 4 | `16x16xbatch256 (native batch layout)` | - | 0.241 ± 0.001 | 0.238 ± 0.000 | 0.933 ± 0.003 | 0.730 ± 0.095 | - | - |
| batched | `batched_qr` | f64 | 4 | `16x16xbatch64 (native batch layout)` | - | 0.067 ± 0.000 | 0.066 ± 0.000 | 0.242 ± 0.001 | 0.238 ± 0.004 | - | - |
| batched | `batched_qr` | f64 | 4 | `2x2xbatch1024 (native batch layout)` | - | 0.242 ± 0.004 | 0.237 ± 0.000 | 0.138 ± 0.000 | 0.213 ± 0.000 | - | - |
| batched | `batched_qr` | f64 | 4 | `2x2xbatch16 (native batch layout)` | - | 0.010 ± 0.000 | 0.008 ± 0.000 | 0.007 ± 0.000 | 0.010 ± 0.000 | - | - |
| batched | `batched_qr` | f64 | 4 | `2x2xbatch256 (native batch layout)` | - | 0.063 ± 0.004 | 0.062 ± 0.000 | 0.038 ± 0.000 | 0.057 ± 0.000 | - | - |
| batched | `batched_qr` | f64 | 4 | `2x2xbatch64 (native batch layout)` | - | 0.019 ± 0.000 | 0.018 ± 0.000 | 0.013 ± 0.000 | 0.020 ± 0.000 | - | - |
| batched | `batched_qr` | f64 | 4 | `4x4xbatch1024 (native batch layout)` | - | 0.150 ± 0.000 | 0.150 ± 0.000 | 0.416 ± 0.001 | 0.623 ± 0.001 | - | - |
| batched | `batched_qr` | f64 | 4 | `4x4xbatch16 (native batch layout)` | - | 0.014 ± 0.000 | 0.013 ± 0.000 | 0.011 ± 0.000 | 0.017 ± 0.000 | - | - |
| batched | `batched_qr` | f64 | 4 | `4x4xbatch256 (native batch layout)` | - | 0.138 ± 0.000 | 0.138 ± 0.000 | 0.108 ± 0.000 | 0.159 ± 0.000 | - | - |
| batched | `batched_qr` | f64 | 4 | `4x4xbatch64 (native batch layout)` | - | 0.038 ± 0.000 | 0.037 ± 0.000 | 0.031 ± 0.000 | 0.043 ± 0.000 | - | - |
| batched | `batched_qr` | f64 | 4 | `8x8xbatch1024 (native batch layout)` | - | 0.365 ± 0.002 | 0.367 ± 0.001 | 1.073 ± 0.004 | 0.803 ± 0.037 | - | - |
| batched | `batched_qr` | f64 | 4 | `8x8xbatch16 (native batch layout)` | - | 0.026 ± 0.000 | 0.025 ± 0.001 | 0.022 ± 0.000 | 0.032 ± 0.000 | - | - |
| batched | `batched_qr` | f64 | 4 | `8x8xbatch256 (native batch layout)` | - | 0.097 ± 0.000 | 0.095 ± 0.000 | 0.278 ± 0.000 | 0.447 ± 0.000 | - | - |
| batched | `batched_qr` | f64 | 4 | `8x8xbatch64 (native batch layout)` | - | 0.088 ± 0.000 | 0.088 ± 0.000 | 0.073 ± 0.000 | 0.115 ± 0.000 | - | - |
| batched | `batched_solve` | f64 | 4 | `16x16xbatch1024 (native batch layout),rhs=1` | - | 0.438 ± 0.003 | 0.462 ± 0.005 | 0.589 ± 0.002 | 1.144 ± 0.264 | - | - |
| batched | `batched_solve` | f64 | 4 | `16x16xbatch16 (native batch layout),rhs=1` | - | 0.032 ± 0.000 | 0.029 ± 0.000 | 0.024 ± 0.000 | 0.039 ± 0.001 | - | - |
| batched | `batched_solve` | f64 | 4 | `16x16xbatch256 (native batch layout),rhs=1` | - | 0.116 ± 0.000 | 0.121 ± 0.001 | 0.166 ± 0.001 | 0.366 ± 0.013 | - | - |
| batched | `batched_solve` | f64 | 4 | `16x16xbatch64 (native batch layout),rhs=1` | - | 0.036 ± 0.000 | 0.037 ± 0.000 | 0.055 ± 0.000 | 0.131 ± 0.005 | - | - |
| batched | `batched_solve` | f64 | 4 | `2x2xbatch1024 (native batch layout),rhs=1` | - | 0.163 ± 0.001 | 0.125 ± 0.000 | 0.057 ± 0.000 | 0.221 ± 0.000 | - | - |
| batched | `batched_solve` | f64 | 4 | `2x2xbatch16 (native batch layout),rhs=1` | - | 0.010 ± 0.000 | 0.009 ± 0.000 | 0.014 ± 0.000 | 0.010 ± 0.000 | - | - |
| batched | `batched_solve` | f64 | 4 | `2x2xbatch256 (native batch layout),rhs=1` | - | 0.045 ± 0.000 | 0.035 ± 0.000 | 0.025 ± 0.000 | 0.060 ± 0.000 | - | - |
| batched | `batched_solve` | f64 | 4 | `2x2xbatch64 (native batch layout),rhs=1` | - | 0.015 ± 0.000 | 0.012 ± 0.000 | 0.016 ± 0.000 | 0.017 ± 0.000 | - | - |
| batched | `batched_solve` | f64 | 4 | `4x4xbatch1024 (native batch layout),rhs=1` | - | 0.069 ± 0.000 | 0.075 ± 0.002 | 0.079 ± 0.000 | 0.320 ± 0.000 | - | - |
| batched | `batched_solve` | f64 | 4 | `4x4xbatch16 (native batch layout),rhs=1` | - | 0.009 ± 0.000 | 0.008 ± 0.000 | 0.015 ± 0.000 | 0.013 ± 0.000 | - | - |
| batched | `batched_solve` | f64 | 4 | `4x4xbatch256 (native batch layout),rhs=1` | - | 0.062 ± 0.000 | 0.053 ± 0.000 | 0.030 ± 0.000 | 0.085 ± 0.000 | - | - |
| batched | `batched_solve` | f64 | 4 | `4x4xbatch64 (native batch layout),rhs=1` | - | 0.019 ± 0.000 | 0.017 ± 0.000 | 0.018 ± 0.000 | 0.026 ± 0.000 | - | - |
| batched | `batched_solve` | f64 | 4 | `8x8xbatch1024 (native batch layout),rhs=1` | - | 0.169 ± 0.000 | 0.170 ± 0.002 | 0.225 ± 0.000 | 0.615 ± 0.017 | - | - |
| batched | `batched_solve` | f64 | 4 | `8x8xbatch16 (native batch layout),rhs=1` | - | 0.015 ± 0.000 | 0.013 ± 0.000 | 0.017 ± 0.000 | 0.014 ± 0.001 | - | - |
| batched | `batched_solve` | f64 | 4 | `8x8xbatch256 (native batch layout),rhs=1` | - | 0.049 ± 0.000 | 0.048 ± 0.000 | 0.072 ± 0.000 | 0.169 ± 0.001 | - | - |
| batched | `batched_solve` | f64 | 4 | `8x8xbatch64 (native batch layout),rhs=1` | - | 0.045 ± 0.000 | 0.039 ± 0.000 | 0.028 ± 0.000 | 0.048 ± 0.000 | - | - |
| batched | `batched_svd` | f64 | 4 | `16x16xbatch1024 (native batch layout)` | - | 6.834 ± 0.005 | 6.843 ± 0.008 | 39.832 ± 0.042 | 10.359 ± 9.770 | - | - |
| batched | `batched_svd` | f64 | 4 | `16x16xbatch16 (native batch layout)` | - | 0.115 ± 0.000 | 0.115 ± 0.000 | 0.612 ± 0.001 | 0.236 ± 0.004 | - | - |
| batched | `batched_svd` | f64 | 4 | `16x16xbatch256 (native batch layout)` | - | 1.717 ± 0.002 | 1.721 ± 0.002 | 10.016 ± 0.016 | 5.109 ± 0.071 | - | - |
| batched | `batched_svd` | f64 | 4 | `16x16xbatch64 (native batch layout)` | - | 0.437 ± 0.001 | 0.436 ± 0.000 | 2.485 ± 0.005 | 0.725 ± 0.006 | - | - |
| batched | `batched_svd` | f64 | 4 | `2x2xbatch1024 (native batch layout)` | - | 0.970 ± 0.001 | 0.969 ± 0.001 | 0.919 ± 0.002 | 1.049 ± 0.006 | - | - |
| batched | `batched_svd` | f64 | 4 | `2x2xbatch16 (native batch layout)` | - | 0.023 ± 0.000 | 0.021 ± 0.000 | 0.021 ± 0.000 | 0.025 ± 0.000 | - | - |
| batched | `batched_svd` | f64 | 4 | `2x2xbatch256 (native batch layout)` | - | 0.247 ± 0.000 | 0.245 ± 0.000 | 0.235 ± 0.000 | 0.263 ± 0.000 | - | - |
| batched | `batched_svd` | f64 | 4 | `2x2xbatch64 (native batch layout)` | - | 0.066 ± 0.000 | 0.064 ± 0.000 | 0.064 ± 0.000 | 0.074 ± 0.001 | - | - |
| batched | `batched_svd` | f64 | 4 | `4x4xbatch1024 (native batch layout)` | - | 0.702 ± 0.001 | 0.702 ± 0.001 | 3.583 ± 0.002 | 1.112 ± 0.005 | - | - |
| batched | `batched_svd` | f64 | 4 | `4x4xbatch16 (native batch layout)` | - | 0.048 ± 0.000 | 0.047 ± 0.000 | 0.062 ± 0.000 | 0.062 ± 0.000 | - | - |
| batched | `batched_svd` | f64 | 4 | `4x4xbatch256 (native batch layout)` | - | 0.688 ± 0.001 | 0.686 ± 0.000 | 0.902 ± 0.001 | 0.854 ± 0.003 | - | - |
| batched | `batched_svd` | f64 | 4 | `4x4xbatch64 (native batch layout)` | - | 0.176 ± 0.000 | 0.175 ± 0.000 | 0.229 ± 0.000 | 0.216 ± 0.000 | - | - |
| batched | `batched_svd` | f64 | 4 | `8x8xbatch1024 (native batch layout)` | - | 1.995 ± 0.001 | 1.995 ± 0.003 | 12.178 ± 0.016 | 5.431 ± 2.581 | - | - |
| batched | `batched_svd` | f64 | 4 | `8x8xbatch16 (native batch layout)` | - | 0.129 ± 0.000 | 0.127 ± 0.000 | 0.195 ± 0.000 | 0.191 ± 0.011 | - | - |
| batched | `batched_svd` | f64 | 4 | `8x8xbatch256 (native batch layout)` | - | 0.512 ± 0.001 | 0.506 ± 0.001 | 3.052 ± 0.002 | 0.753 ± 0.004 | - | - |
| batched | `batched_svd` | f64 | 4 | `8x8xbatch64 (native batch layout)` | - | 0.135 ± 0.000 | 0.133 ± 0.000 | 0.765 ± 0.001 | 0.467 ± 0.007 | - | - |
| batched | `grad_sum_batched_matmul_backward` | f64 | 4 | `16x16xbatch1024 (native batch layout)` | - | 0.330 ± 0.002 | 0.228 ± 0.001 | 6.025 ± 0.048 | 1.968 ± 0.075 | - | - |
| batched | `grad_sum_batched_matmul_backward` | f64 | 4 | `16x16xbatch16 (native batch layout)` | - | 0.038 ± 0.001 | 0.023 ± 0.000 | 0.168 ± 0.001 | 0.033 ± 0.001 | - | - |
| batched | `grad_sum_batched_matmul_backward` | f64 | 4 | `16x16xbatch256 (native batch layout)` | - | 0.108 ± 0.001 | 0.074 ± 0.000 | 1.621 ± 0.016 | 0.488 ± 0.005 | - | - |
| batched | `grad_sum_batched_matmul_backward` | f64 | 4 | `16x16xbatch64 (native batch layout)` | - | 0.052 ± 0.001 | 0.034 ± 0.000 | 0.451 ± 0.002 | 0.122 ± 0.002 | - | - |
| batched | `grad_sum_batched_matmul_backward` | f64 | 4 | `2x2xbatch1024 (native batch layout)` | - | 0.024 ± 0.000 | 0.014 ± 0.000 | 0.127 ± 0.000 | 0.015 ± 0.000 | - | - |
| batched | `grad_sum_batched_matmul_backward` | f64 | 4 | `2x2xbatch16 (native batch layout)` | - | 0.024 ± 0.000 | 0.009 ± 0.000 | 0.069 ± 0.000 | 0.008 ± 0.000 | - | - |
| batched | `grad_sum_batched_matmul_backward` | f64 | 4 | `2x2xbatch256 (native batch layout)` | - | 0.019 ± 0.000 | 0.010 ± 0.000 | 0.083 ± 0.000 | 0.014 ± 0.000 | - | - |
| batched | `grad_sum_batched_matmul_backward` | f64 | 4 | `2x2xbatch64 (native batch layout)` | - | 0.019 ± 0.000 | 0.008 ± 0.000 | 0.072 ± 0.000 | 0.010 ± 0.000 | - | - |
| batched | `grad_sum_batched_matmul_backward` | f64 | 4 | `4x4xbatch1024 (native batch layout)` | - | 0.056 ± 0.001 | 0.038 ± 0.000 | 0.173 ± 0.001 | 0.525 ± 0.001 | - | - |
| batched | `grad_sum_batched_matmul_backward` | f64 | 4 | `4x4xbatch16 (native batch layout)` | - | 0.021 ± 0.000 | 0.009 ± 0.000 | 0.073 ± 0.000 | 0.013 ± 0.000 | - | - |
| batched | `grad_sum_batched_matmul_backward` | f64 | 4 | `4x4xbatch256 (native batch layout)` | - | 0.035 ± 0.000 | 0.026 ± 0.000 | 0.144 ± 0.000 | 0.136 ± 0.000 | - | - |
| batched | `grad_sum_batched_matmul_backward` | f64 | 4 | `4x4xbatch64 (native batch layout)` | - | 0.022 ± 0.000 | 0.013 ± 0.000 | 0.087 ± 0.000 | 0.038 ± 0.000 | - | - |
| batched | `grad_sum_batched_matmul_backward` | f64 | 4 | `8x8xbatch1024 (native batch layout)` | - | 0.165 ± 0.001 | 0.130 ± 0.001 | 4.582 ± 0.015 | 0.858 ± 0.005 | - | - |
| batched | `grad_sum_batched_matmul_backward` | f64 | 4 | `8x8xbatch16 (native batch layout)` | - | 0.026 ± 0.000 | 0.015 ± 0.000 | 0.143 ± 0.000 | 0.016 ± 0.000 | - | - |
| batched | `grad_sum_batched_matmul_backward` | f64 | 4 | `8x8xbatch256 (native batch layout)` | - | 0.067 ± 0.000 | 0.049 ± 0.000 | 1.201 ± 0.009 | 0.214 ± 0.003 | - | - |
| batched | `grad_sum_batched_matmul_backward` | f64 | 4 | `8x8xbatch64 (native batch layout)` | - | 0.039 ± 0.001 | 0.027 ± 0.000 | 0.356 ± 0.001 | 0.057 ± 0.000 | - | - |
| batched | `grad_sum_batched_solve_backward` | f64 | 4 | `16x16xbatch1024 (native batch layout),rhs=1` | - | 0.721 ± 0.005 | 1.805 ± 0.012 | 1.129 ± 0.009 | 2.651 ± 0.265 | - | - |
| batched | `grad_sum_batched_solve_backward` | f64 | 4 | `16x16xbatch16 (native batch layout),rhs=1` | - | 0.063 ± 0.001 | 0.118 ± 0.000 | 0.083 ± 0.000 | 0.062 ± 0.000 | - | - |
| batched | `grad_sum_batched_solve_backward` | f64 | 4 | `16x16xbatch256 (native batch layout),rhs=1` | - | 0.209 ± 0.004 | 0.485 ± 0.001 | 0.371 ± 0.001 | 0.685 ± 0.024 | - | - |
| batched | `grad_sum_batched_solve_backward` | f64 | 4 | `16x16xbatch64 (native batch layout),rhs=1` | - | 0.101 ± 0.001 | 0.196 ± 0.007 | 0.172 ± 0.002 | 0.212 ± 0.003 | - | - |
| batched | `grad_sum_batched_solve_backward` | f64 | 4 | `2x2xbatch1024 (native batch layout),rhs=1` | - | 0.306 ± 0.003 | 0.597 ± 0.003 | 0.137 ± 0.000 | 0.455 ± 0.001 | - | - |
| batched | `grad_sum_batched_solve_backward` | f64 | 4 | `2x2xbatch16 (native batch layout),rhs=1` | - | 0.044 ± 0.000 | 0.050 ± 0.000 | 0.052 ± 0.000 | 0.018 ± 0.000 | - | - |
| batched | `grad_sum_batched_solve_backward` | f64 | 4 | `2x2xbatch256 (native batch layout),rhs=1` | - | 0.095 ± 0.001 | 0.169 ± 0.000 | 0.073 ± 0.000 | 0.120 ± 0.001 | - | - |
| batched | `grad_sum_batched_solve_backward` | f64 | 4 | `2x2xbatch64 (native batch layout),rhs=1` | - | 0.043 ± 0.001 | 0.062 ± 0.000 | 0.056 ± 0.000 | 0.035 ± 0.000 | - | - |
| batched | `grad_sum_batched_solve_backward` | f64 | 4 | `4x4xbatch1024 (native batch layout),rhs=1` | - | 0.280 ± 0.002 | 0.471 ± 0.001 | 0.216 ± 0.001 | 0.648 ± 0.001 | - | - |
| batched | `grad_sum_batched_solve_backward` | f64 | 4 | `4x4xbatch16 (native batch layout),rhs=1` | - | 0.037 ± 0.001 | 0.045 ± 0.000 | 0.053 ± 0.000 | 0.017 ± 0.003 | - | - |
| batched | `grad_sum_batched_solve_backward` | f64 | 4 | `4x4xbatch256 (native batch layout),rhs=1` | - | 0.116 ± 0.001 | 0.228 ± 0.000 | 0.094 ± 0.000 | 0.171 ± 0.001 | - | - |
| batched | `grad_sum_batched_solve_backward` | f64 | 4 | `4x4xbatch64 (native batch layout),rhs=1` | - | 0.049 ± 0.001 | 0.077 ± 0.000 | 0.062 ± 0.000 | 0.049 ± 0.000 | - | - |
| batched | `grad_sum_batched_solve_backward` | f64 | 4 | `8x8xbatch1024 (native batch layout),rhs=1` | - | 0.311 ± 0.003 | 0.730 ± 0.003 | 0.557 ± 0.001 | 1.138 ± 0.029 | - | - |
| batched | `grad_sum_batched_solve_backward` | f64 | 4 | `8x8xbatch16 (native batch layout),rhs=1` | - | 0.042 ± 0.001 | 0.062 ± 0.000 | 0.061 ± 0.000 | 0.027 ± 0.000 | - | - |
| batched | `grad_sum_batched_solve_backward` | f64 | 4 | `8x8xbatch256 (native batch layout),rhs=1` | - | 0.158 ± 0.001 | 0.297 ± 0.001 | 0.222 ± 0.001 | 0.309 ± 0.001 | - | - |
| batched | `grad_sum_batched_solve_backward` | f64 | 4 | `8x8xbatch64 (native batch layout),rhs=1` | - | 0.084 ± 0.000 | 0.166 ± 0.001 | 0.095 ± 0.000 | 0.086 ± 0.001 | - | - |
| large | `eigh` | f64 | 4 | `1024x1024` | - | 31.564 ± 0.066 | 31.353 ± 0.282 | 83.268 ± 2.379 | 101.651 ± 5.018 | - | - |
| large | `eigh` | f64 | 4 | `128x128` | - | 0.611 ± 0.002 | 0.608 ± 0.001 | 0.717 ± 0.002 | 1.172 ± 0.005 | - | - |
| large | `eigh` | f64 | 4 | `256x256` | - | 2.606 ± 0.010 | 2.628 ± 0.009 | 3.092 ± 0.007 | 4.789 ± 0.017 | - | - |
| large | `eigh` | f64 | 4 | `512x512` | - | 5.727 ± 0.029 | 5.642 ± 0.021 | 13.914 ± 0.036 | 24.330 ± 1.926 | - | - |
| large | `eigh` | f64 | 4 | `64x64` | - | 0.180 ± 0.000 | 0.176 ± 0.000 | 0.192 ± 0.000 | 0.294 ± 0.000 | - | - |
| large | `grad_sum_eigh_jvp` | f64 | 4 | `1024x1024` | - | 40.436 ± 0.084 | 71.978 ± 0.731 | 146.153 ± 1.806 | 128.221 ± 5.633 | - | - |
| large | `grad_sum_eigh_jvp` | f64 | 4 | `256x256` | - | 2.875 ± 0.008 | 5.107 ± 0.021 | 4.035 ± 0.017 | 6.092 ± 0.523 | - | - |
| large | `grad_sum_eigh_jvp` | f64 | 4 | `512x512` | - | 7.129 ± 0.025 | 14.253 ± 0.164 | 22.449 ± 0.049 | 26.168 ± 0.877 | - | - |
| large | `grad_sum_eigh_vjp` | f64 | 4 | `1024x1024` | - | 40.294 ± 0.097 | 71.101 ± 0.770 | 102.881 ± 0.694 | 131.641 ± 1.906 | - | - |
| large | `grad_sum_eigh_vjp` | f64 | 4 | `256x256` | - | 2.849 ± 0.008 | 5.117 ± 0.122 | 3.489 ± 0.012 | 5.883 ± 0.495 | - | - |
| large | `grad_sum_eigh_vjp` | f64 | 4 | `512x512` | - | 7.071 ± 0.017 | 14.337 ± 0.024 | 16.981 ± 0.032 | 26.549 ± 0.113 | - | - |
| large | `grad_sum_lu_jvp` | f64 | 4 | `1024x1024` | - | 91.657 ± 1.369 | 43.944 ± 0.147 | 189.228 ± 2.959 | 62.037 ± 1.299 | - | - |
| large | `grad_sum_lu_jvp` | f64 | 4 | `256x256` | - | 2.114 ± 0.006 | 1.535 ± 0.003 | 3.700 ± 0.050 | 1.349 ± 0.050 | - | - |
| large | `grad_sum_lu_jvp` | f64 | 4 | `512x512` | - | 16.134 ± 0.040 | 7.196 ± 0.050 | 29.994 ± 0.183 | 9.366 ± 0.119 | - | - |
| large | `grad_sum_lu_vjp` | f64 | 4 | `1024x1024` | - | 92.885 ± 0.639 | 47.945 ± 0.202 | 86.859 ± 1.312 | 61.218 ± 2.481 | - | - |
| large | `grad_sum_lu_vjp` | f64 | 4 | `256x256` | - | 2.090 ± 0.013 | 1.549 ± 0.003 | 1.789 ± 0.010 | 1.414 ± 0.060 | - | - |
| large | `grad_sum_lu_vjp` | f64 | 4 | `512x512` | - | 15.963 ± 0.074 | 7.632 ± 0.037 | 12.564 ± 0.020 | 9.610 ± 0.087 | - | - |
| large | `grad_sum_matmul` | f64 | 4 | `1024x1024` | - | 6.248 ± 0.008 | 6.237 ± 0.012 | 18.917 ± 0.033 | 13.416 ± 0.062 | - | - |
| large | `grad_sum_matmul` | f64 | 4 | `128x128` | - | 0.022 ± 0.000 | 0.022 ± 0.000 | 0.051 ± 0.000 | 0.065 ± 0.002 | - | - |
| large | `grad_sum_matmul` | f64 | 4 | `256x256` | - | 0.113 ± 0.001 | 0.113 ± 0.000 | 0.272 ± 0.001 | 0.297 ± 0.009 | - | - |
| large | `grad_sum_matmul` | f64 | 4 | `512x512` | - | 0.802 ± 0.004 | 0.804 ± 0.008 | 3.162 ± 0.015 | 1.846 ± 0.040 | - | - |
| large | `grad_sum_matmul` | f64 | 4 | `64x64` | - | 0.009 ± 0.000 | 0.010 ± 0.000 | 0.016 ± 0.000 | 0.022 ± 0.003 | - | - |
| large | `grad_sum_matmul_backward` | f64 | 4 | `1024x1024` | - | 22.421 ± 0.052 | 21.564 ± 0.033 | 52.048 ± 0.050 | 40.081 ± 0.565 | - | - |
| large | `grad_sum_matmul_backward` | f64 | 4 | `128x128` | - | 0.086 ± 0.001 | 0.065 ± 0.000 | 0.173 ± 0.001 | 0.151 ± 0.005 | - | - |
| large | `grad_sum_matmul_backward` | f64 | 4 | `256x256` | - | 0.395 ± 0.001 | 0.353 ± 0.001 | 0.842 ± 0.002 | 0.743 ± 0.009 | - | - |
| large | `grad_sum_matmul_backward` | f64 | 4 | `512x512` | - | 2.850 ± 0.014 | 2.740 ± 0.019 | 8.146 ± 0.023 | 5.449 ± 0.125 | - | - |
| large | `grad_sum_matmul_backward` | f64 | 4 | `64x64` | - | 0.038 ± 0.000 | 0.026 ± 0.000 | 0.064 ± 0.000 | 0.052 ± 0.000 | - | - |
| large | `grad_sum_qr_jvp` | f64 | 4 | `1024x1024` | - | 103.105 ± 6.418 | 63.773 ± 0.072 | 122.555 ± 1.499 | 106.177 ± 2.012 | - | - |
| large | `grad_sum_qr_jvp` | f64 | 4 | `256x256` | - | 2.319 ± 0.009 | 1.972 ± 0.005 | 2.830 ± 0.014 | 3.389 ± 0.300 | - | - |
| large | `grad_sum_qr_jvp` | f64 | 4 | `512x512` | - | 14.989 ± 0.078 | 10.673 ± 0.037 | 20.285 ± 0.108 | 17.673 ± 0.227 | - | - |
| large | `grad_sum_qr_vjp` | f64 | 4 | `1024x1024` | - | 99.267 ± 1.042 | 63.578 ± 0.059 | 124.465 ± 0.662 | 106.121 ± 2.971 | - | - |
| large | `grad_sum_qr_vjp` | f64 | 4 | `256x256` | - | 2.294 ± 0.009 | 1.976 ± 0.005 | 3.055 ± 0.042 | 3.722 ± 0.378 | - | - |
| large | `grad_sum_qr_vjp` | f64 | 4 | `512x512` | - | 14.910 ± 0.046 | 10.568 ± 0.065 | 22.723 ± 0.176 | 18.428 ± 0.134 | - | - |
| large | `grad_sum_solve_backward` | f64 | 4 | `1024x1024,rhs=1` | - | 4.095 ± 0.118 | 12.004 ± 0.045 | 9.336 ± 0.036 | 8.169 ± 0.575 | - | - |
| large | `grad_sum_solve_backward` | f64 | 4 | `128x128,rhs=1` | - | 0.100 ± 0.003 | 0.215 ± 0.001 | 0.170 ± 0.001 | 0.126 ± 0.002 | - | - |
| large | `grad_sum_solve_backward` | f64 | 4 | `256x256,rhs=1` | - | 0.268 ± 0.005 | 0.666 ± 0.002 | 0.353 ± 0.002 | 0.449 ± 0.040 | - | - |
| large | `grad_sum_solve_backward` | f64 | 4 | `512x512,rhs=1` | - | 0.844 ± 0.042 | 2.422 ± 0.006 | 1.929 ± 0.011 | 2.674 ± 0.008 | - | - |
| large | `grad_sum_solve_backward` | f64 | 4 | `64x64,rhs=1` | - | 0.052 ± 0.001 | 0.091 ± 0.001 | 0.073 ± 0.000 | 0.042 ± 0.001 | - | - |
| large | `grad_sum_solve_jvp` | f64 | 4 | `1024x1024,rhs=1` | - | 4.245 ± 0.028 | 8.025 ± 0.014 | 9.065 ± 0.069 | 7.775 ± 0.042 | - | - |
| large | `grad_sum_solve_jvp` | f64 | 4 | `256x256,rhs=1` | - | 0.257 ± 0.001 | 0.455 ± 0.002 | 0.518 ± 0.014 | 0.380 ± 0.074 | - | - |
| large | `grad_sum_solve_jvp` | f64 | 4 | `512x512,rhs=1` | - | 0.905 ± 0.005 | 1.598 ± 0.007 | 1.923 ± 0.028 | 2.216 ± 0.479 | - | - |
| large | `grad_sum_solve_vjp` | f64 | 4 | `1024x1024,rhs=1` | - | 4.038 ± 0.014 | 7.709 ± 0.007 | 14.975 ± 0.033 | 7.873 ± 0.419 | - | - |
| large | `grad_sum_solve_vjp` | f64 | 4 | `256x256,rhs=1` | - | 0.258 ± 0.001 | 0.451 ± 0.005 | 0.581 ± 0.013 | 0.381 ± 0.008 | - | - |
| large | `grad_sum_solve_vjp` | f64 | 4 | `512x512,rhs=1` | - | 0.903 ± 0.003 | 1.592 ± 0.003 | 2.871 ± 0.011 | 1.772 ± 0.080 | - | - |
| large | `grad_sum_svd_s_backward` | f64 | 4 | `1024x1024` | - | 132.484 ± 0.370 | 213.657 ± 0.515 | 284.699 ± 0.346 | 362.784 ± 7.590 | - | - |
| large | `grad_sum_svd_s_backward` | f64 | 4 | `128x128` | - | 1.516 ± 0.005 | 2.496 ± 0.085 | 2.170 ± 0.008 | 2.224 ± 0.008 | - | - |
| large | `grad_sum_svd_s_backward` | f64 | 4 | `256x256` | - | 7.484 ± 0.023 | 11.989 ± 0.025 | 10.178 ± 0.048 | 10.319 ± 0.051 | - | - |
| large | `grad_sum_svd_s_backward` | f64 | 4 | `512x512` | - | 21.764 ± 0.059 | 39.445 ± 0.083 | 63.467 ± 0.167 | 75.564 ± 1.585 | - | - |
| large | `grad_sum_svd_s_backward` | f64 | 4 | `64x64` | - | 0.413 ± 0.002 | 0.621 ± 0.014 | 0.536 ± 0.004 | 0.500 ± 0.005 | - | - |
| large | `grad_sum_svd_s_jvp` | f64 | 4 | `1024x1024` | - | 135.532 ± 0.716 | 200.720 ± 1.659 | 336.077 ± 5.454 | 349.002 ± 10.313 | - | - |
| large | `grad_sum_svd_s_jvp` | f64 | 4 | `256x256` | - | 7.416 ± 0.052 | 12.099 ± 0.023 | 11.018 ± 0.031 | 10.264 ± 0.131 | - | - |
| large | `grad_sum_svd_s_jvp` | f64 | 4 | `512x512` | - | 22.098 ± 0.066 | 39.707 ± 0.114 | 63.034 ± 0.051 | 73.004 ± 1.188 | - | - |
| large | `grad_sum_svd_s_vjp` | f64 | 4 | `1024x1024` | - | 132.399 ± 0.512 | 212.448 ± 1.203 | 297.249 ± 6.678 | 359.603 ± 6.509 | - | - |
| large | `grad_sum_svd_s_vjp` | f64 | 4 | `256x256` | - | 7.359 ± 0.013 | 12.069 ± 0.009 | 10.364 ± 0.025 | 10.287 ± 0.056 | - | - |
| large | `grad_sum_svd_s_vjp` | f64 | 4 | `512x512` | - | 21.805 ± 0.053 | 38.315 ± 0.031 | 62.205 ± 0.677 | 72.621 ± 0.446 | - | - |
| large | `matmul` | f64 | 4 | `1024x1024` | - | 6.225 ± 0.007 | 6.210 ± 0.011 | 17.875 ± 0.084 | 13.230 ± 0.055 | - | - |
| large | `matmul` | f64 | 4 | `128x128` | - | 0.019 ± 0.000 | 0.020 ± 0.000 | 0.055 ± 0.001 | 0.051 ± 0.011 | - | - |
| large | `matmul` | f64 | 4 | `256x256` | - | 0.104 ± 0.001 | 0.105 ± 0.000 | 0.282 ± 0.004 | 0.270 ± 0.032 | - | - |
| large | `matmul` | f64 | 4 | `512x512` | - | 0.789 ± 0.004 | 0.790 ± 0.002 | 3.153 ± 0.014 | 1.793 ± 0.080 | - | - |
| large | `matmul_rect` | f64 | 4 | `1024x256 * 256x1024` | - | 1.561 ± 0.007 | 1.558 ± 0.006 | 4.500 ± 0.031 | 3.378 ± 0.152 | - | - |
| large | `matmul_rect` | f64 | 4 | `256x1024 * 1024x256` | - | 0.404 ± 0.002 | 0.393 ± 0.002 | 0.972 ± 0.006 | 0.989 ± 0.037 | - | - |
| large | `qr` | f64 | 4 | `1024x1024` | - | 14.487 ± 0.016 | 14.662 ± 0.093 | 45.668 ± 0.079 | 53.598 ± 0.266 | - | - |
| large | `qr` | f64 | 4 | `128x128` | - | 0.212 ± 0.003 | 0.207 ± 0.001 | 0.328 ± 0.001 | 0.534 ± 0.002 | - | - |
| large | `qr` | f64 | 4 | `256x256` | - | 0.619 ± 0.006 | 0.610 ± 0.005 | 1.423 ± 0.004 | 2.323 ± 0.102 | - | - |
| large | `qr` | f64 | 4 | `512x512` | - | 2.743 ± 0.006 | 2.689 ± 0.009 | 9.655 ± 0.021 | 11.044 ± 0.114 | - | - |
| large | `qr` | f64 | 4 | `64x64` | - | 0.059 ± 0.000 | 0.056 ± 0.000 | 0.095 ± 0.000 | 0.077 ± 0.001 | - | - |
| large | `solve` | f64 | 4 | `1024x1024,rhs=1` | - | 4.020 ± 0.008 | 3.765 ± 0.005 | 8.378 ± 0.023 | 7.629 ± 0.291 | - | - |
| large | `solve` | f64 | 4 | `1024x1024,rhs=16` | - | 4.272 ± 0.016 | 3.961 ± 0.009 | 9.375 ± 0.063 | 7.994 ± 0.663 | - | - |
| large | `solve` | f64 | 4 | `1024x1024,rhs=64` | - | 4.957 ± 0.010 | 4.458 ± 0.005 | 10.226 ± 0.075 | 9.346 ± 1.226 | - | - |
| large | `solve` | f64 | 4 | `128x128,rhs=1` | - | 0.073 ± 0.002 | 0.060 ± 0.002 | 0.116 ± 0.000 | 0.107 ± 0.001 | - | - |
| large | `solve` | f64 | 4 | `128x128,rhs=16` | - | 0.086 ± 0.001 | 0.068 ± 0.001 | 0.137 ± 0.001 | 0.167 ± 0.001 | - | - |
| large | `solve` | f64 | 4 | `128x128,rhs=64` | - | 0.137 ± 0.001 | 0.095 ± 0.001 | 0.171 ± 0.001 | 0.209 ± 0.031 | - | - |
| large | `solve` | f64 | 4 | `256x256,rhs=1` | - | 0.220 ± 0.001 | 0.193 ± 0.001 | 0.266 ± 0.001 | 0.584 ± 0.007 | - | - |
| large | `solve` | f64 | 4 | `256x256,rhs=16` | - | 0.257 ± 0.001 | 0.214 ± 0.004 | 0.322 ± 0.002 | 1.160 ± 0.097 | - | - |
| large | `solve` | f64 | 4 | `256x256,rhs=64` | - | 0.391 ± 0.001 | 0.299 ± 0.007 | 0.416 ± 0.005 | 0.553 ± 0.200 | - | - |
| large | `solve` | f64 | 4 | `512x512,rhs=1` | - | 0.871 ± 0.006 | 0.741 ± 0.004 | 1.642 ± 0.008 | 1.979 ± 0.189 | - | - |
| large | `solve` | f64 | 4 | `512x512,rhs=16` | - | 0.986 ± 0.002 | 0.817 ± 0.002 | 1.879 ± 0.009 | 2.572 ± 0.247 | - | - |
| large | `solve` | f64 | 4 | `512x512,rhs=64` | - | 1.255 ± 0.003 | 0.997 ± 0.003 | 2.215 ± 0.012 | 2.311 ± 0.446 | - | - |
| large | `solve` | f64 | 4 | `64x64,rhs=1` | - | 0.030 ± 0.000 | 0.024 ± 0.000 | 0.035 ± 0.000 | 0.031 ± 0.000 | - | - |
| large | `solve` | f64 | 4 | `64x64,rhs=16` | - | 0.032 ± 0.000 | 0.026 ± 0.000 | 0.045 ± 0.000 | 0.045 ± 0.003 | - | - |
| large | `solve` | f64 | 4 | `64x64,rhs=64` | - | 0.055 ± 0.001 | 0.037 ± 0.001 | 0.056 ± 0.001 | 0.106 ± 0.002 | - | - |
| large | `svd` | f64 | 4 | `1024x1024` | - | 119.424 ± 0.588 | 109.790 ± 0.188 | 233.373 ± 1.408 | 304.628 ± 2.397 | - | - |
| large | `svd` | f64 | 4 | `128x128` | - | 1.442 ± 0.002 | 1.440 ± 0.005 | 1.941 ± 0.007 | 2.091 ± 0.007 | - | - |
| large | `svd` | f64 | 4 | `256x256` | - | 7.038 ± 0.012 | 7.092 ± 0.019 | 9.433 ± 0.049 | 9.777 ± 0.286 | - | - |
| large | `svd` | f64 | 4 | `512x512` | - | 20.020 ± 0.023 | 20.009 ± 0.051 | 48.184 ± 0.688 | 65.474 ± 1.385 | - | - |
| large | `svd` | f64 | 4 | `64x64` | - | 0.370 ± 0.001 | 0.365 ± 0.001 | 0.473 ± 0.001 | 0.466 ± 0.005 | - | - |
| small | `eigh` | f64 | 4 | `16x16` | - | 0.025 ± 0.000 | 0.021 ± 0.000 | 0.022 ± 0.000 | 0.030 ± 0.000 | - | - |
| small | `eigh` | f64 | 4 | `2x2` | - | 0.006 ± 0.000 | 0.004 ± 0.000 | 0.005 ± 0.000 | 0.007 ± 0.000 | - | - |
| small | `eigh` | f64 | 4 | `32x32` | - | 0.065 ± 0.000 | 0.060 ± 0.000 | 0.074 ± 0.000 | 0.083 ± 0.001 | - | - |
| small | `eigh` | f64 | 4 | `4x4` | - | 0.009 ± 0.000 | 0.005 ± 0.000 | 0.007 ± 0.000 | 0.008 ± 0.000 | - | - |
| small | `eigh` | f64 | 4 | `8x8` | - | 0.013 ± 0.000 | 0.008 ± 0.000 | 0.010 ± 0.000 | 0.013 ± 0.000 | - | - |
| small | `einsum_ij_jk_ik` | f64 | 4 | `16x16` | - | 0.003 ± 0.000 | 0.007 ± 0.000 | 0.010 ± 0.000 | 0.096 ± 0.001 | - | - |
| small | `einsum_ij_jk_ik` | f64 | 4 | `2x2` | - | 0.003 ± 0.000 | 0.006 ± 0.000 | 0.009 ± 0.000 | 0.093 ± 0.001 | - | - |
| small | `einsum_ij_jk_ik` | f64 | 4 | `32x32` | - | 0.006 ± 0.000 | 0.011 ± 0.000 | 0.014 ± 0.000 | 0.096 ± 0.002 | - | - |
| small | `einsum_ij_jk_ik` | f64 | 4 | `4x4` | - | 0.003 ± 0.000 | 0.006 ± 0.000 | 0.010 ± 0.000 | 0.094 ± 0.001 | - | - |
| small | `einsum_ij_jk_ik` | f64 | 4 | `8x8` | - | 0.003 ± 0.000 | 0.006 ± 0.000 | 0.010 ± 0.000 | 0.095 ± 0.001 | - | - |
| small | `grad_sum_eigh_jvp` | f64 | 4 | `16x16` | - | 0.063 ± 0.000 | 0.050 ± 0.000 | 0.104 ± 0.002 | 0.028 ± 0.000 | - | - |
| small | `grad_sum_eigh_jvp` | f64 | 4 | `2x2` | - | 0.050 ± 0.000 | 0.022 ± 0.000 | 0.081 ± 0.001 | 0.008 ± 0.000 | - | - |
| small | `grad_sum_eigh_jvp` | f64 | 4 | `32x32` | - | 0.114 ± 0.001 | 0.130 ± 0.001 | 0.172 ± 0.003 | 0.089 ± 0.001 | - | - |
| small | `grad_sum_eigh_jvp` | f64 | 4 | `4x4` | - | 0.049 ± 0.000 | 0.024 ± 0.000 | 0.082 ± 0.002 | 0.010 ± 0.000 | - | - |
| small | `grad_sum_eigh_jvp` | f64 | 4 | `8x8` | - | 0.053 ± 0.000 | 0.030 ± 0.000 | 0.087 ± 0.002 | 0.011 ± 0.000 | - | - |
| small | `grad_sum_eigh_vjp` | f64 | 4 | `16x16` | - | 0.060 ± 0.000 | 0.049 ± 0.000 | 0.088 ± 0.001 | 0.029 ± 0.000 | - | - |
| small | `grad_sum_eigh_vjp` | f64 | 4 | `2x2` | - | 0.047 ± 0.000 | 0.021 ± 0.000 | 0.067 ± 0.001 | 0.008 ± 0.000 | - | - |
| small | `grad_sum_eigh_vjp` | f64 | 4 | `32x32` | - | 0.111 ± 0.000 | 0.127 ± 0.003 | 0.149 ± 0.001 | 0.089 ± 0.001 | - | - |
| small | `grad_sum_eigh_vjp` | f64 | 4 | `4x4` | - | 0.046 ± 0.000 | 0.023 ± 0.000 | 0.070 ± 0.000 | 0.010 ± 0.000 | - | - |
| small | `grad_sum_eigh_vjp` | f64 | 4 | `8x8` | - | 0.050 ± 0.000 | 0.029 ± 0.000 | 0.074 ± 0.000 | 0.011 ± 0.000 | - | - |
| small | `grad_sum_lu_jvp` | f64 | 4 | `16x16` | - | 0.145 ± 0.000 | 0.033 ± 0.000 | 0.150 ± 0.001 | 0.014 ± 0.000 | - | - |
| small | `grad_sum_lu_jvp` | f64 | 4 | `2x2` | - | 0.164 ± 0.000 | 0.027 ± 0.000 | 0.135 ± 0.001 | 0.009 ± 0.000 | - | - |
| small | `grad_sum_lu_jvp` | f64 | 4 | `32x32` | - | 0.196 ± 0.003 | 0.060 ± 0.001 | 0.186 ± 0.004 | 0.024 ± 0.000 | - | - |
| small | `grad_sum_lu_jvp` | f64 | 4 | `4x4` | - | 0.147 ± 0.000 | 0.028 ± 0.000 | 0.135 ± 0.002 | 0.010 ± 0.000 | - | - |
| small | `grad_sum_lu_jvp` | f64 | 4 | `8x8` | - | 0.160 ± 0.000 | 0.029 ± 0.000 | 0.137 ± 0.002 | 0.015 ± 0.000 | - | - |
| small | `grad_sum_lu_vjp` | f64 | 4 | `16x16` | - | 0.141 ± 0.000 | 0.032 ± 0.000 | 0.119 ± 0.001 | 0.013 ± 0.000 | - | - |
| small | `grad_sum_lu_vjp` | f64 | 4 | `2x2` | - | 0.165 ± 0.001 | 0.025 ± 0.000 | 0.107 ± 0.001 | 0.009 ± 0.000 | - | - |
| small | `grad_sum_lu_vjp` | f64 | 4 | `32x32` | - | 0.191 ± 0.003 | 0.060 ± 0.001 | 0.143 ± 0.001 | 0.023 ± 0.000 | - | - |
| small | `grad_sum_lu_vjp` | f64 | 4 | `4x4` | - | 0.146 ± 0.000 | 0.026 ± 0.000 | 0.109 ± 0.001 | 0.010 ± 0.000 | - | - |
| small | `grad_sum_lu_vjp` | f64 | 4 | `8x8` | - | 0.158 ± 0.000 | 0.027 ± 0.000 | 0.111 ± 0.001 | 0.014 ± 0.000 | - | - |
| small | `grad_sum_matmul_backward` | f64 | 4 | `16x16` | - | 0.021 ± 0.000 | 0.009 ± 0.000 | 0.031 ± 0.000 | 0.012 ± 0.001 | - | - |
| small | `grad_sum_matmul_backward` | f64 | 4 | `2x2` | - | 0.025 ± 0.001 | 0.008 ± 0.000 | 0.028 ± 0.000 | 0.008 ± 0.001 | - | - |
| small | `grad_sum_matmul_backward` | f64 | 4 | `32x32` | - | 0.033 ± 0.001 | 0.021 ± 0.000 | 0.042 ± 0.000 | 0.013 ± 0.000 | - | - |
| small | `grad_sum_matmul_backward` | f64 | 4 | `4x4` | - | 0.023 ± 0.000 | 0.008 ± 0.000 | 0.029 ± 0.000 | 0.009 ± 0.001 | - | - |
| small | `grad_sum_matmul_backward` | f64 | 4 | `8x8` | - | 0.023 ± 0.000 | 0.008 ± 0.000 | 0.029 ± 0.000 | 0.009 ± 0.001 | - | - |
| small | `grad_sum_qr_jvp` | f64 | 4 | `16x16` | - | 0.157 ± 0.000 | 0.045 ± 0.000 | 0.107 ± 0.002 | 0.013 ± 0.000 | - | - |
| small | `grad_sum_qr_jvp` | f64 | 4 | `2x2` | - | 0.174 ± 0.000 | 0.034 ± 0.000 | 0.095 ± 0.002 | 0.009 ± 0.000 | - | - |
| small | `grad_sum_qr_jvp` | f64 | 4 | `32x32` | - | 0.215 ± 0.005 | 0.084 ± 0.001 | 0.133 ± 0.002 | 0.035 ± 0.000 | - | - |
| small | `grad_sum_qr_jvp` | f64 | 4 | `4x4` | - | 0.160 ± 0.001 | 0.035 ± 0.000 | 0.096 ± 0.001 | 0.010 ± 0.000 | - | - |
| small | `grad_sum_qr_jvp` | f64 | 4 | `8x8` | - | 0.169 ± 0.000 | 0.038 ± 0.000 | 0.098 ± 0.001 | 0.014 ± 0.000 | - | - |
| small | `grad_sum_qr_vjp` | f64 | 4 | `16x16` | - | 0.152 ± 0.000 | 0.044 ± 0.000 | 0.110 ± 0.001 | 0.012 ± 0.000 | - | - |
| small | `grad_sum_qr_vjp` | f64 | 4 | `2x2` | - | 0.176 ± 0.000 | 0.034 ± 0.000 | 0.097 ± 0.000 | 0.009 ± 0.000 | - | - |
| small | `grad_sum_qr_vjp` | f64 | 4 | `32x32` | - | 0.212 ± 0.005 | 0.085 ± 0.001 | 0.136 ± 0.000 | 0.035 ± 0.000 | - | - |
| small | `grad_sum_qr_vjp` | f64 | 4 | `4x4` | - | 0.161 ± 0.000 | 0.035 ± 0.000 | 0.100 ± 0.001 | 0.010 ± 0.000 | - | - |
| small | `grad_sum_qr_vjp` | f64 | 4 | `8x8` | - | 0.169 ± 0.000 | 0.038 ± 0.000 | 0.101 ± 0.001 | 0.012 ± 0.000 | - | - |
| small | `grad_sum_solve_backward` | f64 | 4 | `16x16,rhs=1` | - | 0.051 ± 0.001 | 0.031 ± 0.000 | 0.047 ± 0.000 | 0.014 ± 0.001 | - | - |
| small | `grad_sum_solve_backward` | f64 | 4 | `2x2,rhs=1` | - | 0.042 ± 0.000 | 0.026 ± 0.000 | 0.044 ± 0.000 | 0.010 ± 0.000 | - | - |
| small | `grad_sum_solve_backward` | f64 | 4 | `32x32,rhs=1` | - | 0.055 ± 0.001 | 0.042 ± 0.000 | 0.054 ± 0.000 | 0.015 ± 0.001 | - | - |
| small | `grad_sum_solve_backward` | f64 | 4 | `4x4,rhs=1` | - | 0.045 ± 0.001 | 0.025 ± 0.000 | 0.045 ± 0.000 | 0.011 ± 0.000 | - | - |
| small | `grad_sum_solve_backward` | f64 | 4 | `8x8,rhs=1` | - | 0.050 ± 0.001 | 0.027 ± 0.000 | 0.045 ± 0.000 | 0.012 ± 0.000 | - | - |
| small | `grad_sum_solve_jvp` | f64 | 4 | `16x16,rhs=1` | - | 0.041 ± 0.000 | 0.021 ± 0.000 | 0.222 ± 0.001 | 0.012 ± 0.000 | - | - |
| small | `grad_sum_solve_jvp` | f64 | 4 | `2x2,rhs=1` | - | 0.032 ± 0.000 | 0.018 ± 0.000 | 0.214 ± 0.002 | 0.009 ± 0.000 | - | - |
| small | `grad_sum_solve_jvp` | f64 | 4 | `32x32,rhs=1` | - | 0.044 ± 0.000 | 0.028 ± 0.000 | 0.231 ± 0.002 | 0.012 ± 0.000 | - | - |
| small | `grad_sum_solve_jvp` | f64 | 4 | `4x4,rhs=1` | - | 0.035 ± 0.000 | 0.018 ± 0.000 | 0.216 ± 0.001 | 0.009 ± 0.000 | - | - |
| small | `grad_sum_solve_jvp` | f64 | 4 | `8x8,rhs=1` | - | 0.040 ± 0.000 | 0.019 ± 0.000 | 0.216 ± 0.001 | 0.010 ± 0.000 | - | - |
| small | `grad_sum_solve_vjp` | f64 | 4 | `16x16,rhs=1` | - | 0.044 ± 0.000 | 0.021 ± 0.000 | 0.097 ± 0.001 | 0.013 ± 0.000 | - | - |
| small | `grad_sum_solve_vjp` | f64 | 4 | `2x2,rhs=1` | - | 0.036 ± 0.000 | 0.017 ± 0.000 | 0.092 ± 0.001 | 0.010 ± 0.000 | - | - |
| small | `grad_sum_solve_vjp` | f64 | 4 | `32x32,rhs=1` | - | 0.047 ± 0.000 | 0.028 ± 0.000 | 0.108 ± 0.001 | 0.013 ± 0.000 | - | - |
| small | `grad_sum_solve_vjp` | f64 | 4 | `4x4,rhs=1` | - | 0.040 ± 0.000 | 0.017 ± 0.000 | 0.092 ± 0.000 | 0.010 ± 0.000 | - | - |
| small | `grad_sum_solve_vjp` | f64 | 4 | `8x8,rhs=1` | - | 0.044 ± 0.000 | 0.018 ± 0.000 | 0.094 ± 0.000 | 0.011 ± 0.000 | - | - |
| small | `grad_sum_svd_s_backward` | f64 | 4 | `16x16` | - | 0.064 ± 0.001 | 0.056 ± 0.000 | 0.072 ± 0.000 | 0.048 ± 0.000 | - | - |
| small | `grad_sum_svd_s_backward` | f64 | 4 | `2x2` | - | 0.039 ± 0.000 | 0.014 ± 0.000 | 0.032 ± 0.000 | 0.009 ± 0.000 | - | - |
| small | `grad_sum_svd_s_backward` | f64 | 4 | `32x32` | - | 0.155 ± 0.001 | 0.185 ± 0.002 | 0.179 ± 0.001 | 0.137 ± 0.001 | - | - |
| small | `grad_sum_svd_s_backward` | f64 | 4 | `4x4` | - | 0.040 ± 0.000 | 0.018 ± 0.000 | 0.036 ± 0.000 | 0.011 ± 0.000 | - | - |
| small | `grad_sum_svd_s_backward` | f64 | 4 | `8x8` | - | 0.046 ± 0.001 | 0.027 ± 0.000 | 0.045 ± 0.000 | 0.015 ± 0.000 | - | - |
| small | `grad_sum_svd_s_jvp` | f64 | 4 | `16x16` | - | 0.063 ± 0.000 | 0.057 ± 0.000 | 0.173 ± 0.003 | 0.046 ± 0.000 | - | - |
| small | `grad_sum_svd_s_jvp` | f64 | 4 | `2x2` | - | 0.035 ± 0.000 | 0.016 ± 0.000 | 0.123 ± 0.001 | 0.009 ± 0.000 | - | - |
| small | `grad_sum_svd_s_jvp` | f64 | 4 | `32x32` | - | 0.154 ± 0.007 | 0.185 ± 0.002 | 0.298 ± 0.004 | 0.135 ± 0.001 | - | - |
| small | `grad_sum_svd_s_jvp` | f64 | 4 | `4x4` | - | 0.037 ± 0.000 | 0.019 ± 0.000 | 0.126 ± 0.001 | 0.012 ± 0.000 | - | - |
| small | `grad_sum_svd_s_jvp` | f64 | 4 | `8x8` | - | 0.044 ± 0.000 | 0.028 ± 0.000 | 0.138 ± 0.001 | 0.014 ± 0.000 | - | - |
| small | `grad_sum_svd_s_vjp` | f64 | 4 | `16x16` | - | 0.052 ± 0.000 | 0.056 ± 0.000 | 0.118 ± 0.001 | 0.046 ± 0.000 | - | - |
| small | `grad_sum_svd_s_vjp` | f64 | 4 | `2x2` | - | 0.027 ± 0.000 | 0.014 ± 0.000 | 0.075 ± 0.001 | 0.009 ± 0.000 | - | - |
| small | `grad_sum_svd_s_vjp` | f64 | 4 | `32x32` | - | 0.140 ± 0.002 | 0.183 ± 0.003 | 0.229 ± 0.003 | 0.135 ± 0.001 | - | - |
| small | `grad_sum_svd_s_vjp` | f64 | 4 | `4x4` | - | 0.028 ± 0.000 | 0.018 ± 0.000 | 0.079 ± 0.001 | 0.012 ± 0.000 | - | - |
| small | `grad_sum_svd_s_vjp` | f64 | 4 | `8x8` | - | 0.034 ± 0.000 | 0.027 ± 0.000 | 0.089 ± 0.001 | 0.015 ± 0.000 | - | - |
| small | `matmul` | f64 | 4 | `16x16` | - | 0.002 ± 0.000 | 0.003 ± 0.000 | 0.002 ± 0.000 | 0.006 ± 0.000 | - | - |
| small | `matmul` | f64 | 4 | `2x2` | - | 0.002 ± 0.000 | 0.003 ± 0.000 | 0.002 ± 0.000 | 0.005 ± 0.000 | - | - |
| small | `matmul` | f64 | 4 | `32x32` | - | 0.006 ± 0.000 | 0.007 ± 0.000 | 0.005 ± 0.000 | 0.007 ± 0.000 | - | - |
| small | `matmul` | f64 | 4 | `4x4` | - | 0.002 ± 0.000 | 0.003 ± 0.000 | 0.002 ± 0.000 | 0.006 ± 0.000 | - | - |
| small | `matmul` | f64 | 4 | `64x64` | - | 0.007 ± 0.000 | 0.008 ± 0.000 | 0.017 ± 0.000 | 0.021 ± 0.004 | - | - |
| small | `matmul` | f64 | 4 | `8x8` | - | 0.003 ± 0.000 | 0.003 ± 0.000 | 0.002 ± 0.000 | 0.007 ± 0.001 | - | - |
| small | `qr` | f64 | 4 | `16x16` | - | 0.009 ± 0.000 | 0.007 ± 0.000 | 0.009 ± 0.000 | 0.013 ± 0.000 | - | - |
| small | `qr` | f64 | 4 | `2x2` | - | 0.006 ± 0.000 | 0.004 ± 0.000 | 0.005 ± 0.000 | 0.007 ± 0.000 | - | - |
| small | `qr` | f64 | 4 | `32x32` | - | 0.018 ± 0.000 | 0.016 ± 0.000 | 0.021 ± 0.000 | 0.022 ± 0.001 | - | - |
| small | `qr` | f64 | 4 | `4x4` | - | 0.007 ± 0.000 | 0.004 ± 0.000 | 0.005 ± 0.000 | 0.007 ± 0.000 | - | - |
| small | `qr` | f64 | 4 | `8x8` | - | 0.008 ± 0.000 | 0.005 ± 0.000 | 0.006 ± 0.000 | 0.009 ± 0.000 | - | - |
| small | `solve` | f64 | 4 | `16x16,rhs=1` | - | 0.009 ± 0.000 | 0.006 ± 0.000 | 0.013 ± 0.000 | 0.009 ± 0.000 | - | - |
| small | `solve` | f64 | 4 | `16x16,rhs=4` | - | 0.008 ± 0.000 | 0.006 ± 0.000 | 0.014 ± 0.000 | 0.009 ± 0.000 | - | - |
| small | `solve` | f64 | 4 | `2x2,rhs=1` | - | 0.006 ± 0.000 | 0.004 ± 0.000 | 0.012 ± 0.000 | 0.006 ± 0.000 | - | - |
| small | `solve` | f64 | 4 | `2x2,rhs=4` | - | 0.006 ± 0.000 | 0.004 ± 0.000 | 0.012 ± 0.000 | 0.006 ± 0.000 | - | - |
| small | `solve` | f64 | 4 | `32x32,rhs=1` | - | 0.012 ± 0.000 | 0.009 ± 0.000 | 0.018 ± 0.000 | 0.009 ± 0.000 | - | - |
| small | `solve` | f64 | 4 | `32x32,rhs=4` | - | 0.011 ± 0.000 | 0.009 ± 0.000 | 0.021 ± 0.000 | 0.011 ± 0.000 | - | - |
| small | `solve` | f64 | 4 | `4x4,rhs=1` | - | 0.008 ± 0.000 | 0.004 ± 0.000 | 0.011 ± 0.000 | 0.006 ± 0.000 | - | - |
| small | `solve` | f64 | 4 | `4x4,rhs=4` | - | 0.006 ± 0.000 | 0.004 ± 0.000 | 0.011 ± 0.000 | 0.007 ± 0.000 | - | - |
| small | `solve` | f64 | 4 | `8x8,rhs=1` | - | 0.008 ± 0.000 | 0.005 ± 0.000 | 0.012 ± 0.000 | 0.007 ± 0.000 | - | - |
| small | `solve` | f64 | 4 | `8x8,rhs=4` | - | 0.007 ± 0.000 | 0.005 ± 0.000 | 0.012 ± 0.000 | 0.007 ± 0.000 | - | - |
| small | `svd` | f64 | 4 | `16x16` | - | 0.035 ± 0.000 | 0.031 ± 0.000 | 0.043 ± 0.000 | 0.048 ± 0.000 | - | - |
| small | `svd` | f64 | 4 | `2x2` | - | 0.008 ± 0.000 | 0.005 ± 0.000 | 0.007 ± 0.000 | 0.010 ± 0.000 | - | - |
| small | `svd` | f64 | 4 | `32x32` | - | 0.110 ± 0.000 | 0.106 ± 0.000 | 0.145 ± 0.000 | 0.134 ± 0.001 | - | - |
| small | `svd` | f64 | 4 | `4x4` | - | 0.011 ± 0.000 | 0.007 ± 0.000 | 0.009 ± 0.000 | 0.012 ± 0.000 | - | - |
| small | `svd` | f64 | 4 | `8x8` | - | 0.017 ± 0.000 | 0.012 ± 0.000 | 0.017 ± 0.000 | 0.019 ± 0.000 | - | - |

## Cross-Backend Spread Audit

Rows with a successful cell more than 10x faster than the slowest successful cell are flagged for operation-specific review. This cross-backend spread check is a warning, not a correctness verdict.

- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=4, shape=`16x16xbatch1024 (native batch layout)`): `tenferro-eager` is 13.4x faster than the slowest successful cell (`jax-cpu`, 0.851 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=4, shape=`16x16xbatch1024 (native batch layout)`): `tenferro-trace` is 13.2x faster than the slowest successful cell (`jax-cpu`, 0.851 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=4, shape=`16x16xbatch16 (native batch layout)`): `tenferro-eager` is 14.9x faster than the slowest successful cell (`jax-cpu`, 0.098 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=4, shape=`16x16xbatch16 (native batch layout)`): `tenferro-trace` is 13.5x faster than the slowest successful cell (`jax-cpu`, 0.098 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=4, shape=`16x16xbatch64 (native batch layout)`): `tenferro-eager` is 11.0x faster than the slowest successful cell (`jax-cpu`, 0.102 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=4, shape=`16x16xbatch64 (native batch layout)`): `tenferro-trace` is 10.3x faster than the slowest successful cell (`jax-cpu`, 0.102 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=4, shape=`2x2xbatch1024 (native batch layout)`): `tenferro-eager` is 29.6x faster than the slowest successful cell (`jax-cpu`, 0.097 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=4, shape=`2x2xbatch1024 (native batch layout)`): `tenferro-trace` is 25.7x faster than the slowest successful cell (`jax-cpu`, 0.097 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=4, shape=`2x2xbatch16 (native batch layout)`): `tenferro-eager` is 37.3x faster than the slowest successful cell (`jax-cpu`, 0.095 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=4, shape=`2x2xbatch16 (native batch layout)`): `tenferro-trace` is 32.3x faster than the slowest successful cell (`jax-cpu`, 0.095 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=4, shape=`2x2xbatch256 (native batch layout)`): `tenferro-eager` is 44.1x faster than the slowest successful cell (`jax-cpu`, 0.097 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=4, shape=`2x2xbatch256 (native batch layout)`): `tenferro-trace` is 33.2x faster than the slowest successful cell (`jax-cpu`, 0.097 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=4, shape=`2x2xbatch64 (native batch layout)`): `tenferro-eager` is 49.9x faster than the slowest successful cell (`jax-cpu`, 0.095 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=4, shape=`2x2xbatch64 (native batch layout)`): `tenferro-trace` is 35.7x faster than the slowest successful cell (`jax-cpu`, 0.095 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=4, shape=`4x4xbatch1024 (native batch layout)`): `tenferro-eager` is 17.4x faster than the slowest successful cell (`jax-cpu`, 0.179 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=4, shape=`4x4xbatch1024 (native batch layout)`): `tenferro-trace` is 16.5x faster than the slowest successful cell (`jax-cpu`, 0.179 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=4, shape=`4x4xbatch16 (native batch layout)`): `tenferro-eager` is 40.1x faster than the slowest successful cell (`jax-cpu`, 0.097 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=4, shape=`4x4xbatch16 (native batch layout)`): `tenferro-trace` is 32.5x faster than the slowest successful cell (`jax-cpu`, 0.097 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=4, shape=`4x4xbatch256 (native batch layout)`): `tenferro-eager` is 15.5x faster than the slowest successful cell (`jax-cpu`, 0.098 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=4, shape=`4x4xbatch256 (native batch layout)`): `tenferro-trace` is 13.4x faster than the slowest successful cell (`jax-cpu`, 0.098 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=4, shape=`4x4xbatch64 (native batch layout)`): `tenferro-eager` is 32.8x faster than the slowest successful cell (`jax-cpu`, 0.097 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=4, shape=`4x4xbatch64 (native batch layout)`): `tenferro-trace` is 25.2x faster than the slowest successful cell (`jax-cpu`, 0.097 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=4, shape=`8x8xbatch16 (native batch layout)`): `tenferro-eager` is 24.1x faster than the slowest successful cell (`jax-cpu`, 0.098 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=4, shape=`8x8xbatch16 (native batch layout)`): `tenferro-trace` is 20.6x faster than the slowest successful cell (`jax-cpu`, 0.098 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=4, shape=`8x8xbatch64 (native batch layout)`): `tenferro-eager` is 12.6x faster than the slowest successful cell (`jax-cpu`, 0.098 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=4, shape=`8x8xbatch64 (native batch layout)`): `tenferro-trace` is 11.6x faster than the slowest successful cell (`jax-cpu`, 0.098 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/grad_sum_batched_matmul_backward` (f64, threads=4, shape=`16x16xbatch1024 (native batch layout)`): `tenferro-eager` is 18.3x faster than the slowest successful cell (`pytorch-cpu`, 6.025 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/grad_sum_batched_matmul_backward` (f64, threads=4, shape=`16x16xbatch1024 (native batch layout)`): `tenferro-trace` is 26.5x faster than the slowest successful cell (`pytorch-cpu`, 6.025 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/grad_sum_batched_matmul_backward` (f64, threads=4, shape=`16x16xbatch256 (native batch layout)`): `tenferro-eager` is 15.0x faster than the slowest successful cell (`pytorch-cpu`, 1.621 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/grad_sum_batched_matmul_backward` (f64, threads=4, shape=`16x16xbatch256 (native batch layout)`): `tenferro-trace` is 22.0x faster than the slowest successful cell (`pytorch-cpu`, 1.621 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/grad_sum_batched_matmul_backward` (f64, threads=4, shape=`16x16xbatch64 (native batch layout)`): `tenferro-trace` is 13.3x faster than the slowest successful cell (`pytorch-cpu`, 0.451 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/grad_sum_batched_matmul_backward` (f64, threads=4, shape=`4x4xbatch1024 (native batch layout)`): `tenferro-trace` is 13.7x faster than the slowest successful cell (`jax-cpu`, 0.525 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/grad_sum_batched_matmul_backward` (f64, threads=4, shape=`8x8xbatch1024 (native batch layout)`): `tenferro-eager` is 27.8x faster than the slowest successful cell (`pytorch-cpu`, 4.582 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/grad_sum_batched_matmul_backward` (f64, threads=4, shape=`8x8xbatch1024 (native batch layout)`): `tenferro-trace` is 35.2x faster than the slowest successful cell (`pytorch-cpu`, 4.582 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/grad_sum_batched_matmul_backward` (f64, threads=4, shape=`8x8xbatch256 (native batch layout)`): `tenferro-eager` is 17.9x faster than the slowest successful cell (`pytorch-cpu`, 1.201 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/grad_sum_batched_matmul_backward` (f64, threads=4, shape=`8x8xbatch256 (native batch layout)`): `tenferro-trace` is 24.3x faster than the slowest successful cell (`pytorch-cpu`, 1.201 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/grad_sum_batched_matmul_backward` (f64, threads=4, shape=`8x8xbatch64 (native batch layout)`): `tenferro-trace` is 13.2x faster than the slowest successful cell (`pytorch-cpu`, 0.356 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/einsum_ij_jk_ik` (f64, threads=4, shape=`16x16`): `tenferro-eager` is 36.0x faster than the slowest successful cell (`jax-cpu`, 0.096 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/einsum_ij_jk_ik` (f64, threads=4, shape=`16x16`): `tenferro-trace` is 14.7x faster than the slowest successful cell (`jax-cpu`, 0.096 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/einsum_ij_jk_ik` (f64, threads=4, shape=`2x2`): `tenferro-eager` is 32.3x faster than the slowest successful cell (`jax-cpu`, 0.093 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/einsum_ij_jk_ik` (f64, threads=4, shape=`2x2`): `tenferro-trace` is 14.4x faster than the slowest successful cell (`jax-cpu`, 0.093 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/einsum_ij_jk_ik` (f64, threads=4, shape=`32x32`): `tenferro-eager` is 14.8x faster than the slowest successful cell (`jax-cpu`, 0.096 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/einsum_ij_jk_ik` (f64, threads=4, shape=`4x4`): `tenferro-eager` is 32.6x faster than the slowest successful cell (`jax-cpu`, 0.094 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/einsum_ij_jk_ik` (f64, threads=4, shape=`4x4`): `tenferro-trace` is 15.0x faster than the slowest successful cell (`jax-cpu`, 0.094 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/einsum_ij_jk_ik` (f64, threads=4, shape=`8x8`): `tenferro-eager` is 31.0x faster than the slowest successful cell (`jax-cpu`, 0.095 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/einsum_ij_jk_ik` (f64, threads=4, shape=`8x8`): `tenferro-trace` is 14.9x faster than the slowest successful cell (`jax-cpu`, 0.095 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_eigh_jvp` (f64, threads=4, shape=`2x2`): `jax-cpu` is 10.0x faster than the slowest successful cell (`pytorch-cpu`, 0.081 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_lu_jvp` (f64, threads=4, shape=`16x16`): `jax-cpu` is 10.8x faster than the slowest successful cell (`pytorch-cpu`, 0.150 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_lu_jvp` (f64, threads=4, shape=`2x2`): `jax-cpu` is 17.6x faster than the slowest successful cell (`tenferro-eager`, 0.164 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_lu_jvp` (f64, threads=4, shape=`4x4`): `jax-cpu` is 14.7x faster than the slowest successful cell (`tenferro-eager`, 0.147 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_lu_jvp` (f64, threads=4, shape=`8x8`): `jax-cpu` is 10.9x faster than the slowest successful cell (`tenferro-eager`, 0.160 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_lu_vjp` (f64, threads=4, shape=`16x16`): `jax-cpu` is 10.8x faster than the slowest successful cell (`tenferro-eager`, 0.141 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_lu_vjp` (f64, threads=4, shape=`2x2`): `jax-cpu` is 18.0x faster than the slowest successful cell (`tenferro-eager`, 0.165 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_lu_vjp` (f64, threads=4, shape=`4x4`): `jax-cpu` is 14.5x faster than the slowest successful cell (`tenferro-eager`, 0.146 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_lu_vjp` (f64, threads=4, shape=`8x8`): `jax-cpu` is 11.4x faster than the slowest successful cell (`tenferro-eager`, 0.158 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_qr_jvp` (f64, threads=4, shape=`16x16`): `jax-cpu` is 12.1x faster than the slowest successful cell (`tenferro-eager`, 0.157 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_qr_jvp` (f64, threads=4, shape=`2x2`): `jax-cpu` is 19.3x faster than the slowest successful cell (`tenferro-eager`, 0.174 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_qr_jvp` (f64, threads=4, shape=`4x4`): `jax-cpu` is 15.6x faster than the slowest successful cell (`tenferro-eager`, 0.160 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_qr_jvp` (f64, threads=4, shape=`8x8`): `jax-cpu` is 12.4x faster than the slowest successful cell (`tenferro-eager`, 0.169 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_qr_vjp` (f64, threads=4, shape=`16x16`): `jax-cpu` is 12.7x faster than the slowest successful cell (`tenferro-eager`, 0.152 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_qr_vjp` (f64, threads=4, shape=`2x2`): `jax-cpu` is 20.6x faster than the slowest successful cell (`tenferro-eager`, 0.176 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_qr_vjp` (f64, threads=4, shape=`4x4`): `jax-cpu` is 16.2x faster than the slowest successful cell (`tenferro-eager`, 0.161 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_qr_vjp` (f64, threads=4, shape=`8x8`): `jax-cpu` is 14.3x faster than the slowest successful cell (`tenferro-eager`, 0.169 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_solve_jvp` (f64, threads=4, shape=`16x16,rhs=1`): `jax-cpu` is 18.8x faster than the slowest successful cell (`pytorch-cpu`, 0.222 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_solve_jvp` (f64, threads=4, shape=`16x16,rhs=1`): `tenferro-trace` is 10.4x faster than the slowest successful cell (`pytorch-cpu`, 0.222 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_solve_jvp` (f64, threads=4, shape=`2x2,rhs=1`): `jax-cpu` is 24.1x faster than the slowest successful cell (`pytorch-cpu`, 0.214 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_solve_jvp` (f64, threads=4, shape=`2x2,rhs=1`): `tenferro-trace` is 11.9x faster than the slowest successful cell (`pytorch-cpu`, 0.214 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_solve_jvp` (f64, threads=4, shape=`32x32,rhs=1`): `jax-cpu` is 18.8x faster than the slowest successful cell (`pytorch-cpu`, 0.231 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_solve_jvp` (f64, threads=4, shape=`4x4,rhs=1`): `jax-cpu` is 23.8x faster than the slowest successful cell (`pytorch-cpu`, 0.216 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_solve_jvp` (f64, threads=4, shape=`4x4,rhs=1`): `tenferro-trace` is 11.9x faster than the slowest successful cell (`pytorch-cpu`, 0.216 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_solve_jvp` (f64, threads=4, shape=`8x8,rhs=1`): `jax-cpu` is 22.2x faster than the slowest successful cell (`pytorch-cpu`, 0.216 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_solve_jvp` (f64, threads=4, shape=`8x8,rhs=1`): `tenferro-trace` is 11.4x faster than the slowest successful cell (`pytorch-cpu`, 0.216 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_svd_s_jvp` (f64, threads=4, shape=`2x2`): `jax-cpu` is 13.5x faster than the slowest successful cell (`pytorch-cpu`, 0.123 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_svd_s_jvp` (f64, threads=4, shape=`4x4`): `jax-cpu` is 10.6x faster than the slowest successful cell (`pytorch-cpu`, 0.126 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.

## Physical Bound Audit

This independent check derives minimum logical bytes from dtype and shape for materializing public API operations, plus conservative operation FLOPs for reductions, Frobenius norms, matrix products, triangular solves, and recognized dense linalg families. Decorated shapes (`->`, `rhs=`, and `+`) are parsed explicitly. Operations whose touched region cannot be inferred conservatively from the reported shape are left unmodeled. It assumes at most 100 GB/s and 50 GFLOP/s per requested CPU thread, capped at 1000 GB/s and 3200 GFLOP/s. A cell more than 10x faster than the resulting lower bound is flagged. These deliberately generous ceilings are a sanity screen, not a performance gate.

No cell exceeded the conservative physical bound by more than 10x.
