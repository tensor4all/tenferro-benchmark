# CPU Benchmark Results

- Suite: `cpu/cpu_ops`
- Target profile: `evo2-zen5-16c`
- Suite file: `benchmarks/cpu/einsum.yaml`
- Run metadata: `data/results/evo2-zen5-16c/cpu/einsum/20261229_034422/run.yaml`
- Timestamp: `2026-12-28T18:44:22.858395+00:00`

Latest run: `./scripts/run_all.sh 1`.

This file is generated from one CPU ops run under `data/results/evo2-zen5-16c/cpu/einsum/20261229_034422`.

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

## Tenferro CPU BLAS Backend

- tenferro-rs features: `native`

## Python Backend Providers

- PyTorch: BLAS provider `mkl`, version `2.12.0+cpu`, BLAS_INFO `mkl`, LAPACK_INFO `mkl`
  - linked BLAS/LAPACK libs: `/home/shinaoka/work/evo2-weekly-2026-12-28/checkout/.venv/lib/python3.12/site-packages/torch/lib/libgomp.so.1`
- JAX: dot backend `xla_cpu`, version `0.10.1`, jaxlib `0.10.1`, default backend `cpu`, LAPACK provider `none_detected`

## Threads: 1

- CSV: `data/results/evo2-zen5-16c/cpu/einsum/20261229_034422/cpu_ops_t1_20261229_034422.csv`

## CPU Benchmark Items

Small rows use time/memory-bounded batches, normalized per operation. Tenferro eager/trace share a CPU execution scope outside timing. Eager primal and backward rows reuse a borrowed session entered before sampling. A backward row times the forward pass plus `EagerTensor::backward` run through that session's engine, one operation per sample; its gradients are checked against scalar references before timing, and accumulated gradients are cleared after every sample, outside timing. Raw JSONL records contain batch durations and operation counts.

Median ± IQR (ms). Missing backends are shown as `-`.

| suite | benchmark | dtype | threads | shape | tenferro-rs direct API (ms) | tenferro-rs eager mode (ms) | tenferro-rs trace mode (ms) | PyTorch Python (ms) | JAX Python (XLA CPU) (ms) | Julia (Base/LinearAlgebra) (ms) | Julia (Strided.jl) (ms) |
|---|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|
| batched | `batched_eigh` | f64 | 1 | `16x16xbatch1024 (native batch layout)` | - | 19.129 ± 0.012 | 19.197 ± 0.021 | 18.226 ± 0.022 | 22.455 ± 0.028 | - | - |
| batched | `batched_eigh` | f64 | 1 | `16x16xbatch16 (native batch layout)` | - | 0.294 ± 0.000 | 0.293 ± 0.001 | 0.273 ± 0.000 | 0.355 ± 0.000 | - | - |
| batched | `batched_eigh` | f64 | 1 | `16x16xbatch256 (native batch layout)` | - | 4.785 ± 0.005 | 4.807 ± 0.006 | 4.552 ± 0.010 | 5.673 ± 0.006 | - | - |
| batched | `batched_eigh` | f64 | 1 | `16x16xbatch64 (native batch layout)` | - | 1.189 ± 0.001 | 1.189 ± 0.002 | 1.117 ± 0.003 | 1.424 ± 0.004 | - | - |
| batched | `batched_eigh` | f64 | 1 | `2x2xbatch1024 (native batch layout)` | - | 0.413 ± 0.000 | 0.414 ± 0.001 | 0.332 ± 0.001 | 0.282 ± 0.001 | - | - |
| batched | `batched_eigh` | f64 | 1 | `2x2xbatch16 (native batch layout)` | - | 0.013 ± 0.000 | 0.011 ± 0.000 | 0.011 ± 0.000 | 0.011 ± 0.000 | - | - |
| batched | `batched_eigh` | f64 | 1 | `2x2xbatch256 (native batch layout)` | - | 0.106 ± 0.000 | 0.106 ± 0.000 | 0.087 ± 0.000 | 0.071 ± 0.000 | - | - |
| batched | `batched_eigh` | f64 | 1 | `2x2xbatch64 (native batch layout)` | - | 0.030 ± 0.000 | 0.029 ± 0.000 | 0.026 ± 0.000 | 0.021 ± 0.000 | - | - |
| batched | `batched_eigh` | f64 | 1 | `4x4xbatch1024 (native batch layout)` | - | 1.859 ± 0.002 | 1.861 ± 0.002 | 1.767 ± 0.003 | 1.719 ± 0.004 | - | - |
| batched | `batched_eigh` | f64 | 1 | `4x4xbatch16 (native batch layout)` | - | 0.034 ± 0.000 | 0.033 ± 0.000 | 0.033 ± 0.000 | 0.034 ± 0.000 | - | - |
| batched | `batched_eigh` | f64 | 1 | `4x4xbatch256 (native batch layout)` | - | 0.468 ± 0.000 | 0.468 ± 0.000 | 0.446 ± 0.000 | 0.431 ± 0.001 | - | - |
| batched | `batched_eigh` | f64 | 1 | `4x4xbatch64 (native batch layout)` | - | 0.120 ± 0.000 | 0.120 ± 0.000 | 0.115 ± 0.000 | 0.109 ± 0.000 | - | - |
| batched | `batched_eigh` | f64 | 1 | `8x8xbatch1024 (native batch layout)` | - | 5.307 ± 0.004 | 5.312 ± 0.004 | 5.272 ± 0.003 | 5.899 ± 0.012 | - | - |
| batched | `batched_eigh` | f64 | 1 | `8x8xbatch16 (native batch layout)` | - | 0.086 ± 0.000 | 0.085 ± 0.000 | 0.087 ± 0.000 | 0.095 ± 0.000 | - | - |
| batched | `batched_eigh` | f64 | 1 | `8x8xbatch256 (native batch layout)` | - | 1.330 ± 0.001 | 1.332 ± 0.001 | 1.326 ± 0.003 | 1.473 ± 0.002 | - | - |
| batched | `batched_eigh` | f64 | 1 | `8x8xbatch64 (native batch layout)` | - | 0.334 ± 0.000 | 0.333 ± 0.000 | 0.334 ± 0.001 | 0.371 ± 0.000 | - | - |
| batched | `batched_matmul_ikb_kjb_ijb` | f64 | 1 | `16x16xbatch1024 (native batch layout)` | - | 0.229 ± 0.003 | 0.231 ± 0.002 | 0.677 ± 0.015 | 0.527 ± 0.013 | - | - |
| batched | `batched_matmul_ikb_kjb_ijb` | f64 | 1 | `16x16xbatch16 (native batch layout)` | - | 0.005 ± 0.000 | 0.006 ± 0.000 | 0.020 ± 0.000 | 0.097 ± 0.001 | - | - |
| batched | `batched_matmul_ikb_kjb_ijb` | f64 | 1 | `16x16xbatch256 (native batch layout)` | - | 0.060 ± 0.001 | 0.058 ± 0.000 | 0.165 ± 0.001 | 0.139 ± 0.003 | - | - |
| batched | `batched_matmul_ikb_kjb_ijb` | f64 | 1 | `16x16xbatch64 (native batch layout)` | - | 0.016 ± 0.000 | 0.016 ± 0.000 | 0.049 ± 0.000 | 0.100 ± 0.001 | - | - |
| batched | `batched_matmul_ikb_kjb_ijb` | f64 | 1 | `2x2xbatch1024 (native batch layout)` | - | 0.003 ± 0.000 | 0.004 ± 0.000 | 0.029 ± 0.000 | 0.096 ± 0.000 | - | - |
| batched | `batched_matmul_ikb_kjb_ijb` | f64 | 1 | `2x2xbatch16 (native batch layout)` | - | 0.002 ± 0.000 | 0.003 ± 0.000 | 0.010 ± 0.000 | 0.095 ± 0.001 | - | - |
| batched | `batched_matmul_ikb_kjb_ijb` | f64 | 1 | `2x2xbatch256 (native batch layout)` | - | 0.002 ± 0.000 | 0.003 ± 0.000 | 0.014 ± 0.000 | 0.096 ± 0.001 | - | - |
| batched | `batched_matmul_ikb_kjb_ijb` | f64 | 1 | `2x2xbatch64 (native batch layout)` | - | 0.002 ± 0.000 | 0.003 ± 0.000 | 0.011 ± 0.000 | 0.096 ± 0.001 | - | - |
| batched | `batched_matmul_ikb_kjb_ijb` | f64 | 1 | `4x4xbatch1024 (native batch layout)` | - | 0.023 ± 0.000 | 0.020 ± 0.000 | 0.107 ± 0.000 | 0.101 ± 0.002 | - | - |
| batched | `batched_matmul_ikb_kjb_ijb` | f64 | 1 | `4x4xbatch16 (native batch layout)` | - | 0.002 ± 0.000 | 0.003 ± 0.000 | 0.011 ± 0.000 | 0.096 ± 0.001 | - | - |
| batched | `batched_matmul_ikb_kjb_ijb` | f64 | 1 | `4x4xbatch256 (native batch layout)` | - | 0.007 ± 0.000 | 0.007 ± 0.000 | 0.034 ± 0.000 | 0.096 ± 0.001 | - | - |
| batched | `batched_matmul_ikb_kjb_ijb` | f64 | 1 | `4x4xbatch64 (native batch layout)` | - | 0.003 ± 0.000 | 0.004 ± 0.000 | 0.016 ± 0.000 | 0.096 ± 0.000 | - | - |
| batched | `batched_matmul_ikb_kjb_ijb` | f64 | 1 | `8x8xbatch1024 (native batch layout)` | - | 0.132 ± 0.000 | 0.131 ± 0.001 | 0.158 ± 0.000 | 0.135 ± 0.003 | - | - |
| batched | `batched_matmul_ikb_kjb_ijb` | f64 | 1 | `8x8xbatch16 (native batch layout)` | - | 0.004 ± 0.000 | 0.005 ± 0.000 | 0.012 ± 0.000 | 0.097 ± 0.001 | - | - |
| batched | `batched_matmul_ikb_kjb_ijb` | f64 | 1 | `8x8xbatch256 (native batch layout)` | - | 0.035 ± 0.000 | 0.034 ± 0.000 | 0.046 ± 0.000 | 0.100 ± 0.001 | - | - |
| batched | `batched_matmul_ikb_kjb_ijb` | f64 | 1 | `8x8xbatch64 (native batch layout)` | - | 0.010 ± 0.000 | 0.010 ± 0.000 | 0.019 ± 0.000 | 0.097 ± 0.001 | - | - |
| batched | `batched_qr` | f64 | 1 | `16x16xbatch1024 (native batch layout)` | - | 3.575 ± 0.007 | 3.542 ± 0.008 | 3.904 ± 0.027 | 5.495 ± 0.064 | - | - |
| batched | `batched_qr` | f64 | 1 | `16x16xbatch16 (native batch layout)` | - | 0.060 ± 0.000 | 0.060 ± 0.000 | 0.064 ± 0.000 | 0.088 ± 0.000 | - | - |
| batched | `batched_qr` | f64 | 1 | `16x16xbatch256 (native batch layout)` | - | 0.895 ± 0.002 | 0.895 ± 0.001 | 0.973 ± 0.006 | 1.381 ± 0.003 | - | - |
| batched | `batched_qr` | f64 | 1 | `16x16xbatch64 (native batch layout)` | - | 0.229 ± 0.000 | 0.228 ± 0.000 | 0.248 ± 0.001 | 0.342 ± 0.000 | - | - |
| batched | `batched_qr` | f64 | 1 | `2x2xbatch1024 (native batch layout)` | - | 0.239 ± 0.004 | 0.238 ± 0.000 | 0.163 ± 0.000 | 0.215 ± 0.000 | - | - |
| batched | `batched_qr` | f64 | 1 | `2x2xbatch16 (native batch layout)` | - | 0.010 ± 0.000 | 0.008 ± 0.000 | 0.007 ± 0.000 | 0.011 ± 0.000 | - | - |
| batched | `batched_qr` | f64 | 1 | `2x2xbatch256 (native batch layout)` | - | 0.064 ± 0.004 | 0.062 ± 0.000 | 0.044 ± 0.000 | 0.056 ± 0.000 | - | - |
| batched | `batched_qr` | f64 | 1 | `2x2xbatch64 (native batch layout)` | - | 0.019 ± 0.000 | 0.018 ± 0.000 | 0.014 ± 0.000 | 0.020 ± 0.000 | - | - |
| batched | `batched_qr` | f64 | 1 | `4x4xbatch1024 (native batch layout)` | - | 0.555 ± 0.001 | 0.533 ± 0.000 | 0.447 ± 0.001 | 0.624 ± 0.001 | - | - |
| batched | `batched_qr` | f64 | 1 | `4x4xbatch16 (native batch layout)` | - | 0.014 ± 0.000 | 0.012 ± 0.000 | 0.011 ± 0.000 | 0.017 ± 0.000 | - | - |
| batched | `batched_qr` | f64 | 1 | `4x4xbatch256 (native batch layout)` | - | 0.143 ± 0.000 | 0.136 ± 0.000 | 0.115 ± 0.000 | 0.158 ± 0.000 | - | - |
| batched | `batched_qr` | f64 | 1 | `4x4xbatch64 (native batch layout)` | - | 0.039 ± 0.000 | 0.037 ± 0.000 | 0.032 ± 0.000 | 0.042 ± 0.000 | - | - |
| batched | `batched_qr` | f64 | 1 | `8x8xbatch1024 (native batch layout)` | - | 1.326 ± 0.002 | 1.321 ± 0.001 | 1.149 ± 0.003 | 1.789 ± 0.002 | - | - |
| batched | `batched_qr` | f64 | 1 | `8x8xbatch16 (native batch layout)` | - | 0.025 ± 0.000 | 0.025 ± 0.000 | 0.022 ± 0.000 | 0.031 ± 0.000 | - | - |
| batched | `batched_qr` | f64 | 1 | `8x8xbatch256 (native batch layout)` | - | 0.335 ± 0.001 | 0.332 ± 0.000 | 0.288 ± 0.000 | 0.447 ± 0.000 | - | - |
| batched | `batched_qr` | f64 | 1 | `8x8xbatch64 (native batch layout)` | - | 0.087 ± 0.000 | 0.086 ± 0.000 | 0.075 ± 0.000 | 0.114 ± 0.000 | - | - |
| batched | `batched_solve` | f64 | 1 | `16x16xbatch1024 (native batch layout),rhs=1` | - | 1.707 ± 0.003 | 1.591 ± 0.002 | 1.255 ± 0.006 | 1.868 ± 0.008 | - | - |
| batched | `batched_solve` | f64 | 1 | `16x16xbatch16 (native batch layout),rhs=1` | - | 0.032 ± 0.000 | 0.029 ± 0.000 | 0.033 ± 0.000 | 0.038 ± 0.000 | - | - |
| batched | `batched_solve` | f64 | 1 | `16x16xbatch256 (native batch layout),rhs=1` | - | 0.426 ± 0.000 | 0.400 ± 0.000 | 0.325 ± 0.001 | 0.465 ± 0.000 | - | - |
| batched | `batched_solve` | f64 | 1 | `16x16xbatch64 (native batch layout),rhs=1` | - | 0.113 ± 0.000 | 0.102 ± 0.000 | 0.090 ± 0.000 | 0.121 ± 0.000 | - | - |
| batched | `batched_solve` | f64 | 1 | `2x2xbatch1024 (native batch layout),rhs=1` | - | 0.164 ± 0.000 | 0.126 ± 0.001 | 0.070 ± 0.000 | 0.216 ± 0.000 | - | - |
| batched | `batched_solve` | f64 | 1 | `2x2xbatch16 (native batch layout),rhs=1` | - | 0.010 ± 0.000 | 0.009 ± 0.000 | 0.013 ± 0.000 | 0.010 ± 0.000 | - | - |
| batched | `batched_solve` | f64 | 1 | `2x2xbatch256 (native batch layout),rhs=1` | - | 0.044 ± 0.000 | 0.035 ± 0.000 | 0.027 ± 0.000 | 0.057 ± 0.000 | - | - |
| batched | `batched_solve` | f64 | 1 | `2x2xbatch64 (native batch layout),rhs=1` | - | 0.015 ± 0.000 | 0.012 ± 0.000 | 0.016 ± 0.000 | 0.017 ± 0.000 | - | - |
| batched | `batched_solve` | f64 | 1 | `4x4xbatch1024 (native batch layout),rhs=1` | - | 0.238 ± 0.001 | 0.197 ± 0.000 | 0.102 ± 0.000 | 0.314 ± 0.000 | - | - |
| batched | `batched_solve` | f64 | 1 | `4x4xbatch16 (native batch layout),rhs=1` | - | 0.009 ± 0.000 | 0.008 ± 0.000 | 0.014 ± 0.000 | 0.013 ± 0.000 | - | - |
| batched | `batched_solve` | f64 | 1 | `4x4xbatch256 (native batch layout),rhs=1` | - | 0.063 ± 0.000 | 0.053 ± 0.000 | 0.035 ± 0.000 | 0.082 ± 0.000 | - | - |
| batched | `batched_solve` | f64 | 1 | `4x4xbatch64 (native batch layout),rhs=1` | - | 0.019 ± 0.000 | 0.017 ± 0.000 | 0.019 ± 0.000 | 0.025 ± 0.000 | - | - |
| batched | `batched_solve` | f64 | 1 | `8x8xbatch1024 (native batch layout),rhs=1` | - | 0.629 ± 0.001 | 0.565 ± 0.001 | 0.364 ± 0.001 | 0.661 ± 0.001 | - | - |
| batched | `batched_solve` | f64 | 1 | `8x8xbatch16 (native batch layout),rhs=1` | - | 0.015 ± 0.000 | 0.013 ± 0.000 | 0.018 ± 0.000 | 0.015 ± 0.000 | - | - |
| batched | `batched_solve` | f64 | 1 | `8x8xbatch256 (native batch layout),rhs=1` | - | 0.158 ± 0.000 | 0.143 ± 0.000 | 0.100 ± 0.000 | 0.166 ± 0.000 | - | - |
| batched | `batched_solve` | f64 | 1 | `8x8xbatch64 (native batch layout),rhs=1` | - | 0.044 ± 0.000 | 0.039 ± 0.000 | 0.035 ± 0.000 | 0.046 ± 0.000 | - | - |
| batched | `batched_svd` | f64 | 1 | `16x16xbatch1024 (native batch layout)` | - | 27.042 ± 0.020 | 27.328 ± 0.020 | 40.033 ± 0.040 | 39.823 ± 0.019 | - | - |
| batched | `batched_svd` | f64 | 1 | `16x16xbatch16 (native batch layout)` | - | 0.425 ± 0.000 | 0.426 ± 0.000 | 0.613 ± 0.001 | 0.630 ± 0.000 | - | - |
| batched | `batched_svd` | f64 | 1 | `16x16xbatch256 (native batch layout)` | - | 6.774 ± 0.006 | 6.786 ± 0.002 | 10.044 ± 0.009 | 10.002 ± 0.014 | - | - |
| batched | `batched_svd` | f64 | 1 | `16x16xbatch64 (native batch layout)` | - | 1.702 ± 0.002 | 1.693 ± 0.002 | 2.497 ± 0.006 | 2.524 ± 0.003 | - | - |
| batched | `batched_svd` | f64 | 1 | `2x2xbatch1024 (native batch layout)` | - | 0.964 ± 0.001 | 0.994 ± 0.002 | 0.936 ± 0.003 | 1.034 ± 0.012 | - | - |
| batched | `batched_svd` | f64 | 1 | `2x2xbatch16 (native batch layout)` | - | 0.024 ± 0.000 | 0.021 ± 0.000 | 0.021 ± 0.000 | 0.025 ± 0.000 | - | - |
| batched | `batched_svd` | f64 | 1 | `2x2xbatch256 (native batch layout)` | - | 0.245 ± 0.000 | 0.244 ± 0.000 | 0.239 ± 0.001 | 0.262 ± 0.000 | - | - |
| batched | `batched_svd` | f64 | 1 | `2x2xbatch64 (native batch layout)` | - | 0.065 ± 0.000 | 0.064 ± 0.000 | 0.065 ± 0.000 | 0.074 ± 0.001 | - | - |
| batched | `batched_svd` | f64 | 1 | `4x4xbatch1024 (native batch layout)` | - | 2.737 ± 0.003 | 2.733 ± 0.002 | 3.591 ± 0.018 | 3.374 ± 0.004 | - | - |
| batched | `batched_svd` | f64 | 1 | `4x4xbatch16 (native batch layout)` | - | 0.048 ± 0.000 | 0.047 ± 0.000 | 0.062 ± 0.000 | 0.062 ± 0.000 | - | - |
| batched | `batched_svd` | f64 | 1 | `4x4xbatch256 (native batch layout)` | - | 0.686 ± 0.000 | 0.687 ± 0.001 | 0.903 ± 0.001 | 0.849 ± 0.003 | - | - |
| batched | `batched_svd` | f64 | 1 | `4x4xbatch64 (native batch layout)` | - | 0.176 ± 0.000 | 0.175 ± 0.000 | 0.229 ± 0.000 | 0.214 ± 0.001 | - | - |
| batched | `batched_svd` | f64 | 1 | `8x8xbatch1024 (native batch layout)` | - | 7.928 ± 0.005 | 7.891 ± 0.005 | 12.237 ± 0.015 | 10.789 ± 0.009 | - | - |
| batched | `batched_svd` | f64 | 1 | `8x8xbatch16 (native batch layout)` | - | 0.129 ± 0.000 | 0.128 ± 0.000 | 0.195 ± 0.000 | 0.172 ± 0.000 | - | - |
| batched | `batched_svd` | f64 | 1 | `8x8xbatch256 (native batch layout)` | - | 1.973 ± 0.003 | 1.970 ± 0.002 | 3.069 ± 0.007 | 2.711 ± 0.016 | - | - |
| batched | `batched_svd` | f64 | 1 | `8x8xbatch64 (native batch layout)` | - | 0.499 ± 0.001 | 0.497 ± 0.000 | 0.770 ± 0.001 | 0.679 ± 0.001 | - | - |
| batched | `grad_sum_batched_matmul_backward` | f64 | 1 | `16x16xbatch1024 (native batch layout)` | - | 0.919 ± 0.002 | 0.788 ± 0.002 | 6.615 ± 0.119 | 1.759 ± 0.011 | - | - |
| batched | `grad_sum_batched_matmul_backward` | f64 | 1 | `16x16xbatch16 (native batch layout)` | - | 0.031 ± 0.000 | 0.020 ± 0.000 | 0.172 ± 0.001 | 0.029 ± 0.000 | - | - |
| batched | `grad_sum_batched_matmul_backward` | f64 | 1 | `16x16xbatch256 (native batch layout)` | - | 0.239 ± 0.003 | 0.207 ± 0.001 | 1.693 ± 0.006 | 0.413 ± 0.001 | - | - |
| batched | `grad_sum_batched_matmul_backward` | f64 | 1 | `16x16xbatch64 (native batch layout)` | - | 0.073 ± 0.001 | 0.056 ± 0.001 | 0.477 ± 0.002 | 0.104 ± 0.000 | - | - |
| batched | `grad_sum_batched_matmul_backward` | f64 | 1 | `2x2xbatch1024 (native batch layout)` | - | 0.024 ± 0.000 | 0.014 ± 0.000 | 0.126 ± 0.000 | 0.018 ± 0.001 | - | - |
| batched | `grad_sum_batched_matmul_backward` | f64 | 1 | `2x2xbatch16 (native batch layout)` | - | 0.024 ± 0.000 | 0.009 ± 0.000 | 0.068 ± 0.000 | 0.008 ± 0.000 | - | - |
| batched | `grad_sum_batched_matmul_backward` | f64 | 1 | `2x2xbatch256 (native batch layout)` | - | 0.019 ± 0.000 | 0.009 ± 0.000 | 0.082 ± 0.000 | 0.013 ± 0.000 | - | - |
| batched | `grad_sum_batched_matmul_backward` | f64 | 1 | `2x2xbatch64 (native batch layout)` | - | 0.019 ± 0.000 | 0.008 ± 0.000 | 0.071 ± 0.000 | 0.013 ± 0.000 | - | - |
| batched | `grad_sum_batched_matmul_backward` | f64 | 1 | `4x4xbatch1024 (native batch layout)` | - | 0.085 ± 0.001 | 0.073 ± 0.001 | 0.370 ± 0.001 | 0.356 ± 0.000 | - | - |
| batched | `grad_sum_batched_matmul_backward` | f64 | 1 | `4x4xbatch16 (native batch layout)` | - | 0.021 ± 0.000 | 0.009 ± 0.000 | 0.072 ± 0.000 | 0.013 ± 0.000 | - | - |
| batched | `grad_sum_batched_matmul_backward` | f64 | 1 | `4x4xbatch256 (native batch layout)` | - | 0.034 ± 0.000 | 0.024 ± 0.000 | 0.143 ± 0.000 | 0.092 ± 0.000 | - | - |
| batched | `grad_sum_batched_matmul_backward` | f64 | 1 | `4x4xbatch64 (native batch layout)` | - | 0.023 ± 0.000 | 0.012 ± 0.000 | 0.087 ± 0.000 | 0.026 ± 0.000 | - | - |
| batched | `grad_sum_batched_matmul_backward` | f64 | 1 | `8x8xbatch1024 (native batch layout)` | - | 0.458 ± 0.004 | 0.433 ± 0.001 | 4.682 ± 0.008 | 0.617 ± 0.002 | - | - |
| batched | `grad_sum_batched_matmul_backward` | f64 | 1 | `8x8xbatch16 (native batch layout)` | - | 0.025 ± 0.000 | 0.015 ± 0.000 | 0.143 ± 0.001 | 0.014 ± 0.000 | - | - |
| batched | `grad_sum_batched_matmul_backward` | f64 | 1 | `8x8xbatch256 (native batch layout)` | - | 0.125 ± 0.001 | 0.113 ± 0.000 | 1.216 ± 0.007 | 0.153 ± 0.002 | - | - |
| batched | `grad_sum_batched_matmul_backward` | f64 | 1 | `8x8xbatch64 (native batch layout)` | - | 0.045 ± 0.000 | 0.034 ± 0.000 | 0.360 ± 0.001 | 0.042 ± 0.000 | - | - |
| batched | `grad_sum_batched_solve_backward` | f64 | 1 | `16x16xbatch1024 (native batch layout),rhs=1` | - | 2.294 ± 0.018 | 5.899 ± 0.005 | 2.533 ± 0.081 | 3.173 ± 0.008 | - | - |
| batched | `grad_sum_batched_solve_backward` | f64 | 1 | `16x16xbatch16 (native batch layout),rhs=1` | - | 0.063 ± 0.000 | 0.117 ± 0.000 | 0.090 ± 0.000 | 0.060 ± 0.000 | - | - |
| batched | `grad_sum_batched_solve_backward` | f64 | 1 | `16x16xbatch256 (native batch layout),rhs=1` | - | 0.594 ± 0.004 | 1.500 ± 0.002 | 0.672 ± 0.005 | 0.792 ± 0.001 | - | - |
| batched | `grad_sum_batched_solve_backward` | f64 | 1 | `16x16xbatch64 (native batch layout),rhs=1` | - | 0.167 ± 0.001 | 0.392 ± 0.000 | 0.207 ± 0.001 | 0.205 ± 0.000 | - | - |
| batched | `grad_sum_batched_solve_backward` | f64 | 1 | `2x2xbatch1024 (native batch layout),rhs=1` | - | 0.306 ± 0.001 | 0.597 ± 0.001 | 0.149 ± 0.001 | 0.446 ± 0.000 | - | - |
| batched | `grad_sum_batched_solve_backward` | f64 | 1 | `2x2xbatch16 (native batch layout),rhs=1` | - | 0.044 ± 0.001 | 0.049 ± 0.000 | 0.050 ± 0.000 | 0.018 ± 0.000 | - | - |
| batched | `grad_sum_batched_solve_backward` | f64 | 1 | `2x2xbatch256 (native batch layout),rhs=1` | - | 0.095 ± 0.000 | 0.169 ± 0.000 | 0.074 ± 0.000 | 0.116 ± 0.000 | - | - |
| batched | `grad_sum_batched_solve_backward` | f64 | 1 | `2x2xbatch64 (native batch layout),rhs=1` | - | 0.045 ± 0.000 | 0.062 ± 0.000 | 0.055 ± 0.000 | 0.034 ± 0.000 | - | - |
| batched | `grad_sum_batched_solve_backward` | f64 | 1 | `4x4xbatch1024 (native batch layout),rhs=1` | - | 0.389 ± 0.002 | 0.837 ± 0.001 | 0.237 ± 0.000 | 0.638 ± 0.001 | - | - |
| batched | `grad_sum_batched_solve_backward` | f64 | 1 | `4x4xbatch16 (native batch layout),rhs=1` | - | 0.037 ± 0.000 | 0.044 ± 0.000 | 0.052 ± 0.000 | 0.017 ± 0.000 | - | - |
| batched | `grad_sum_batched_solve_backward` | f64 | 1 | `4x4xbatch256 (native batch layout),rhs=1` | - | 0.116 ± 0.000 | 0.227 ± 0.000 | 0.096 ± 0.000 | 0.165 ± 0.001 | - | - |
| batched | `grad_sum_batched_solve_backward` | f64 | 1 | `4x4xbatch64 (native batch layout),rhs=1` | - | 0.050 ± 0.001 | 0.076 ± 0.000 | 0.061 ± 0.000 | 0.047 ± 0.000 | - | - |
| batched | `grad_sum_batched_solve_backward` | f64 | 1 | `8x8xbatch1024 (native batch layout),rhs=1` | - | 0.927 ± 0.002 | 2.246 ± 0.004 | 0.841 ± 0.002 | 1.200 ± 0.002 | - | - |
| batched | `grad_sum_batched_solve_backward` | f64 | 1 | `8x8xbatch16 (native batch layout),rhs=1` | - | 0.042 ± 0.001 | 0.061 ± 0.000 | 0.061 ± 0.000 | 0.026 ± 0.000 | - | - |
| batched | `grad_sum_batched_solve_backward` | f64 | 1 | `8x8xbatch256 (native batch layout),rhs=1` | - | 0.248 ± 0.004 | 0.581 ± 0.001 | 0.250 ± 0.001 | 0.305 ± 0.000 | - | - |
| batched | `grad_sum_batched_solve_backward` | f64 | 1 | `8x8xbatch64 (native batch layout),rhs=1` | - | 0.083 ± 0.001 | 0.167 ± 0.000 | 0.099 ± 0.000 | 0.083 ± 0.000 | - | - |
| large | `eigh` | f64 | 1 | `1024x1024` | - | 98.581 ± 0.254 | 97.072 ± 0.067 | 260.224 ± 4.528 | 178.840 ± 1.450 | - | - |
| large | `eigh` | f64 | 1 | `128x128` | - | 0.612 ± 0.001 | 0.608 ± 0.001 | 1.226 ± 0.002 | 1.150 ± 0.007 | - | - |
| large | `eigh` | f64 | 1 | `256x256` | - | 2.639 ± 0.016 | 2.682 ± 0.015 | 6.546 ± 0.012 | 5.438 ± 0.008 | - | - |
| large | `eigh` | f64 | 1 | `512x512` | - | 15.169 ± 0.015 | 15.091 ± 0.030 | 41.078 ± 0.046 | 33.895 ± 0.080 | - | - |
| large | `eigh` | f64 | 1 | `64x64` | - | 0.179 ± 0.000 | 0.177 ± 0.001 | 0.266 ± 0.000 | 0.291 ± 0.001 | - | - |
| large | `grad_sum_eigh_jvp` | f64 | 1 | `1024x1024` | - | 128.670 ± 0.712 | 185.162 ± 0.554 | 430.243 ± 2.142 | 289.657 ± 1.544 | - | - |
| large | `grad_sum_eigh_jvp` | f64 | 1 | `256x256` | - | 3.265 ± 0.010 | 5.407 ± 0.029 | 9.349 ± 0.023 | 7.100 ± 0.026 | - | - |
| large | `grad_sum_eigh_jvp` | f64 | 1 | `512x512` | - | 20.535 ± 0.049 | 30.083 ± 0.498 | 64.705 ± 0.183 | 47.800 ± 0.047 | - | - |
| large | `grad_sum_eigh_vjp` | f64 | 1 | `1024x1024` | - | 128.446 ± 1.625 | 184.144 ± 0.561 | 309.352 ± 1.145 | 288.573 ± 1.176 | - | - |
| large | `grad_sum_eigh_vjp` | f64 | 1 | `256x256` | - | 3.251 ± 0.005 | 5.428 ± 0.008 | 7.567 ± 0.018 | 7.090 ± 0.017 | - | - |
| large | `grad_sum_eigh_vjp` | f64 | 1 | `512x512` | - | 20.619 ± 0.716 | 30.842 ± 0.048 | 48.866 ± 0.059 | 48.201 ± 0.307 | - | - |
| large | `grad_sum_lu_jvp` | f64 | 1 | `1024x1024` | - | 303.246 ± 1.619 | 132.327 ± 0.443 | 536.433 ± 1.939 | 212.779 ± 0.658 | - | - |
| large | `grad_sum_lu_jvp` | f64 | 1 | `256x256` | - | 4.778 ± 0.018 | 2.877 ± 0.011 | 9.189 ± 0.010 | 4.062 ± 0.075 | - | - |
| large | `grad_sum_lu_jvp` | f64 | 1 | `512x512` | - | 45.240 ± 0.328 | 18.414 ± 0.061 | 76.279 ± 0.295 | 31.664 ± 0.038 | - | - |
| large | `grad_sum_lu_vjp` | f64 | 1 | `1024x1024` | - | 306.989 ± 0.431 | 148.395 ± 0.125 | 276.751 ± 1.032 | 206.377 ± 14.045 | - | - |
| large | `grad_sum_lu_vjp` | f64 | 1 | `256x256` | - | 4.855 ± 0.066 | 2.990 ± 0.008 | 4.911 ± 0.017 | 3.901 ± 0.006 | - | - |
| large | `grad_sum_lu_vjp` | f64 | 1 | `512x512` | - | 45.125 ± 0.091 | 20.439 ± 0.098 | 38.760 ± 0.057 | 30.377 ± 0.047 | - | - |
| large | `grad_sum_matmul` | f64 | 1 | `1024x1024` | - | 24.138 ± 0.022 | 24.029 ± 0.014 | 55.067 ± 0.084 | 51.622 ± 0.447 | - | - |
| large | `grad_sum_matmul` | f64 | 1 | `128x128` | - | 0.053 ± 0.000 | 0.053 ± 0.000 | 0.124 ± 0.000 | 0.120 ± 0.001 | - | - |
| large | `grad_sum_matmul` | f64 | 1 | `256x256` | - | 0.396 ± 0.000 | 0.390 ± 0.000 | 0.864 ± 0.000 | 0.849 ± 0.001 | - | - |
| large | `grad_sum_matmul` | f64 | 1 | `512x512` | - | 3.006 ± 0.002 | 2.999 ± 0.002 | 7.533 ± 0.013 | 6.546 ± 0.015 | - | - |
| large | `grad_sum_matmul` | f64 | 1 | `64x64` | - | 0.010 ± 0.000 | 0.011 ± 0.000 | 0.021 ± 0.000 | 0.023 ± 0.000 | - | - |
| large | `grad_sum_matmul_backward` | f64 | 1 | `1024x1024` | - | 85.474 ± 0.109 | 85.200 ± 0.039 | 159.435 ± 0.110 | 156.158 ± 0.602 | - | - |
| large | `grad_sum_matmul_backward` | f64 | 1 | `128x128` | - | 0.185 ± 0.001 | 0.163 ± 0.000 | 0.398 ± 0.001 | 0.333 ± 0.001 | - | - |
| large | `grad_sum_matmul_backward` | f64 | 1 | `256x256` | - | 1.235 ± 0.054 | 1.201 ± 0.002 | 2.586 ± 0.003 | 2.527 ± 0.002 | - | - |
| large | `grad_sum_matmul_backward` | f64 | 1 | `512x512` | - | 10.617 ± 0.008 | 10.348 ± 0.009 | 21.379 ± 0.008 | 19.490 ± 0.019 | - | - |
| large | `grad_sum_matmul_backward` | f64 | 1 | `64x64` | - | 0.040 ± 0.001 | 0.029 ± 0.000 | 0.081 ± 0.000 | 0.051 ± 0.000 | - | - |
| large | `grad_sum_qr_jvp` | f64 | 1 | `1024x1024` | - | 356.793 ± 15.993 | 196.753 ± 0.266 | 371.190 ± 5.757 | 282.788 ± 3.520 | - | - |
| large | `grad_sum_qr_jvp` | f64 | 1 | `256x256` | - | 5.632 ± 0.054 | 4.106 ± 0.005 | 6.967 ± 0.006 | 5.420 ± 0.037 | - | - |
| large | `grad_sum_qr_jvp` | f64 | 1 | `512x512` | - | 47.173 ± 0.114 | 28.822 ± 0.032 | 57.758 ± 0.068 | 39.508 ± 0.045 | - | - |
| large | `grad_sum_qr_vjp` | f64 | 1 | `1024x1024` | - | 344.097 ± 5.979 | 196.845 ± 0.118 | 359.483 ± 0.729 | 294.468 ± 2.191 | - | - |
| large | `grad_sum_qr_vjp` | f64 | 1 | `256x256` | - | 5.578 ± 0.030 | 4.086 ± 0.006 | 7.012 ± 0.025 | 5.560 ± 0.019 | - | - |
| large | `grad_sum_qr_vjp` | f64 | 1 | `512x512` | - | 45.952 ± 0.052 | 27.928 ± 0.307 | 56.905 ± 0.065 | 44.101 ± 0.065 | - | - |
| large | `grad_sum_solve_backward` | f64 | 1 | `1024x1024,rhs=1` | - | 11.835 ± 0.252 | 33.231 ± 0.049 | 34.768 ± 0.108 | 19.384 ± 0.057 | - | - |
| large | `grad_sum_solve_backward` | f64 | 1 | `128x128,rhs=1` | - | 0.096 ± 0.002 | 0.213 ± 0.000 | 0.169 ± 0.000 | 0.122 ± 0.000 | - | - |
| large | `grad_sum_solve_backward` | f64 | 1 | `256x256,rhs=1` | - | 0.347 ± 0.003 | 0.936 ± 0.002 | 0.734 ± 0.002 | 0.526 ± 0.001 | - | - |
| large | `grad_sum_solve_backward` | f64 | 1 | `512x512,rhs=1` | - | 1.795 ± 0.007 | 5.152 ± 0.028 | 6.128 ± 0.028 | 3.508 ± 0.013 | - | - |
| large | `grad_sum_solve_backward` | f64 | 1 | `64x64,rhs=1` | - | 0.044 ± 0.001 | 0.073 ± 0.000 | 0.073 ± 0.000 | 0.040 ± 0.000 | - | - |
| large | `grad_sum_solve_jvp` | f64 | 1 | `1024x1024,rhs=1` | - | 11.750 ± 0.120 | 22.417 ± 0.035 | 34.039 ± 0.081 | 19.080 ± 0.027 | - | - |
| large | `grad_sum_solve_jvp` | f64 | 1 | `256x256,rhs=1` | - | 0.340 ± 0.001 | 0.626 ± 0.001 | 0.900 ± 0.013 | 0.510 ± 0.003 | - | - |
| large | `grad_sum_solve_jvp` | f64 | 1 | `512x512,rhs=1` | - | 2.019 ± 0.278 | 3.483 ± 0.005 | 6.039 ± 0.028 | 3.410 ± 0.017 | - | - |
| large | `grad_sum_solve_vjp` | f64 | 1 | `1024x1024,rhs=1` | - | 11.189 ± 0.047 | 21.671 ± 0.062 | 59.215 ± 0.101 | 18.692 ± 0.030 | - | - |
| large | `grad_sum_solve_vjp` | f64 | 1 | `256x256,rhs=1` | - | 0.342 ± 0.002 | 0.628 ± 0.001 | 1.316 ± 0.016 | 0.514 ± 0.001 | - | - |
| large | `grad_sum_solve_vjp` | f64 | 1 | `512x512,rhs=1` | - | 2.294 ± 0.018 | 3.453 ± 0.007 | 9.717 ± 0.026 | 3.410 ± 0.016 | - | - |
| large | `grad_sum_svd_s_backward` | f64 | 1 | `1024x1024` | - | 371.332 ± 4.147 | 509.499 ± 1.896 | 711.077 ± 2.620 | 591.920 ± 2.707 | - | - |
| large | `grad_sum_svd_s_backward` | f64 | 1 | `128x128` | - | 1.562 ± 0.012 | 2.464 ± 0.005 | 2.696 ± 0.012 | 2.201 ± 0.003 | - | - |
| large | `grad_sum_svd_s_backward` | f64 | 1 | `256x256` | - | 7.872 ± 0.014 | 12.440 ± 0.020 | 14.256 ± 0.035 | 12.444 ± 0.023 | - | - |
| large | `grad_sum_svd_s_backward` | f64 | 1 | `512x512` | - | 55.750 ± 0.218 | 78.402 ± 0.182 | 110.761 ± 0.602 | 103.179 ± 0.185 | - | - |
| large | `grad_sum_svd_s_backward` | f64 | 1 | `64x64` | - | 0.404 ± 0.003 | 0.603 ± 0.001 | 0.574 ± 0.003 | 0.489 ± 0.001 | - | - |
| large | `grad_sum_svd_s_jvp` | f64 | 1 | `1024x1024` | - | 384.965 ± 7.739 | 501.287 ± 3.048 | 828.092 ± 7.305 | 582.706 ± 2.315 | - | - |
| large | `grad_sum_svd_s_jvp` | f64 | 1 | `256x256` | - | 8.152 ± 0.011 | 12.508 ± 0.010 | 17.054 ± 0.059 | 12.452 ± 0.038 | - | - |
| large | `grad_sum_svd_s_jvp` | f64 | 1 | `512x512` | - | 56.187 ± 2.070 | 81.060 ± 0.632 | 128.306 ± 0.226 | 100.328 ± 2.738 | - | - |
| large | `grad_sum_svd_s_vjp` | f64 | 1 | `1024x1024` | - | 372.655 ± 4.220 | 507.633 ± 3.566 | 633.360 ± 12.380 | 590.531 ± 5.673 | - | - |
| large | `grad_sum_svd_s_vjp` | f64 | 1 | `256x256` | - | 8.055 ± 0.042 | 12.646 ± 0.013 | 14.268 ± 0.032 | 12.428 ± 0.026 | - | - |
| large | `grad_sum_svd_s_vjp` | f64 | 1 | `512x512` | - | 53.706 ± 3.406 | 78.858 ± 0.121 | 110.976 ± 1.114 | 102.169 ± 0.211 | - | - |
| large | `matmul` | f64 | 1 | `1024x1024` | - | 24.030 ± 0.025 | 23.931 ± 0.015 | 54.584 ± 0.108 | 50.646 ± 0.023 | - | - |
| large | `matmul` | f64 | 1 | `128x128` | - | 0.051 ± 0.000 | 0.051 ± 0.000 | 0.138 ± 0.000 | 0.108 ± 0.001 | - | - |
| large | `matmul` | f64 | 1 | `256x256` | - | 0.380 ± 0.003 | 0.385 ± 0.000 | 0.914 ± 0.001 | 0.819 ± 0.007 | - | - |
| large | `matmul` | f64 | 1 | `512x512` | - | 2.941 ± 0.001 | 2.964 ± 0.003 | 8.107 ± 0.067 | 6.434 ± 0.006 | - | - |
| large | `matmul_rect` | f64 | 1 | `1024x256 * 256x1024` | - | 6.061 ± 0.008 | 6.073 ± 0.004 | 13.478 ± 0.018 | 12.709 ± 0.022 | - | - |
| large | `matmul_rect` | f64 | 1 | `256x1024 * 1024x256` | - | 1.485 ± 0.001 | 1.493 ± 0.003 | 3.405 ± 0.009 | 3.341 ± 0.008 | - | - |
| large | `qr` | f64 | 1 | `1024x1024` | - | 42.048 ± 0.038 | 41.948 ± 0.118 | 136.546 ± 0.282 | 93.390 ± 0.179 | - | - |
| large | `qr` | f64 | 1 | `128x128` | - | 0.205 ± 0.001 | 0.205 ± 0.000 | 0.543 ± 0.001 | 0.468 ± 0.001 | - | - |
| large | `qr` | f64 | 1 | `256x256` | - | 1.099 ± 0.008 | 1.100 ± 0.002 | 3.239 ± 0.005 | 2.168 ± 0.005 | - | - |
| large | `qr` | f64 | 1 | `512x512` | - | 6.609 ± 0.008 | 6.502 ± 0.064 | 24.738 ± 0.078 | 17.010 ± 0.036 | - | - |
| large | `qr` | f64 | 1 | `64x64` | - | 0.055 ± 0.000 | 0.054 ± 0.000 | 0.088 ± 0.000 | 0.075 ± 0.000 | - | - |
| large | `solve` | f64 | 1 | `1024x1024,rhs=1` | - | 10.846 ± 0.263 | 10.660 ± 0.010 | 33.680 ± 0.048 | 19.128 ± 0.057 | - | - |
| large | `solve` | f64 | 1 | `1024x1024,rhs=16` | - | 11.343 ± 0.023 | 11.089 ± 0.013 | 34.942 ± 0.173 | 19.729 ± 0.030 | - | - |
| large | `solve` | f64 | 1 | `1024x1024,rhs=64` | - | 12.791 ± 0.015 | 12.321 ± 0.013 | 38.175 ± 0.066 | 21.853 ± 0.062 | - | - |
| large | `solve` | f64 | 1 | `128x128,rhs=1` | - | 0.064 ± 0.000 | 0.059 ± 0.000 | 0.116 ± 0.000 | 0.103 ± 0.000 | - | - |
| large | `solve` | f64 | 1 | `128x128,rhs=16` | - | 0.079 ± 0.000 | 0.067 ± 0.000 | 0.152 ± 0.001 | 0.193 ± 0.004 | - | - |
| large | `solve` | f64 | 1 | `128x128,rhs=64` | - | 0.135 ± 0.001 | 0.097 ± 0.001 | 0.244 ± 0.002 | 0.286 ± 0.004 | - | - |
| large | `solve` | f64 | 1 | `256x256,rhs=1` | - | 0.304 ± 0.001 | 0.294 ± 0.001 | 0.648 ± 0.003 | 0.483 ± 0.001 | - | - |
| large | `solve` | f64 | 1 | `256x256,rhs=16` | - | 0.346 ± 0.003 | 0.321 ± 0.003 | 0.749 ± 0.005 | 0.623 ± 0.005 | - | - |
| large | `solve` | f64 | 1 | `256x256,rhs=64` | - | 0.512 ± 0.003 | 0.436 ± 0.003 | 1.032 ± 0.004 | 0.877 ± 0.004 | - | - |
| large | `solve` | f64 | 1 | `512x512,rhs=1` | - | 1.773 ± 0.010 | 1.688 ± 0.005 | 5.866 ± 0.009 | 3.370 ± 0.006 | - | - |
| large | `solve` | f64 | 1 | `512x512,rhs=16` | - | 1.881 ± 0.083 | 1.757 ± 0.066 | 6.279 ± 0.014 | 3.596 ± 0.015 | - | - |
| large | `solve` | f64 | 1 | `512x512,rhs=64` | - | 2.309 ± 0.004 | 2.106 ± 0.002 | 7.350 ± 0.018 | 4.306 ± 0.015 | - | - |
| large | `solve` | f64 | 1 | `64x64,rhs=1` | - | 0.022 ± 0.000 | 0.018 ± 0.000 | 0.035 ± 0.000 | 0.030 ± 0.000 | - | - |
| large | `solve` | f64 | 1 | `64x64,rhs=16` | - | 0.027 ± 0.000 | 0.021 ± 0.000 | 0.045 ± 0.000 | 0.050 ± 0.001 | - | - |
| large | `solve` | f64 | 1 | `64x64,rhs=64` | - | 0.049 ± 0.000 | 0.030 ± 0.000 | 0.077 ± 0.000 | 0.137 ± 0.000 | - | - |
| large | `svd` | f64 | 1 | `1024x1024` | - | 324.846 ± 3.392 | 310.301 ± 3.386 | 589.935 ± 1.187 | 463.878 ± 2.910 | - | - |
| large | `svd` | f64 | 1 | `128x128` | - | 1.434 ± 0.002 | 1.427 ± 0.003 | 2.375 ± 0.003 | 2.023 ± 0.003 | - | - |
| large | `svd` | f64 | 1 | `256x256` | - | 7.097 ± 0.016 | 7.065 ± 0.008 | 12.928 ± 0.024 | 10.807 ± 0.015 | - | - |
| large | `svd` | f64 | 1 | `512x512` | - | 49.207 ± 0.111 | 48.959 ± 0.039 | 91.412 ± 0.454 | 82.434 ± 0.254 | - | - |
| large | `svd` | f64 | 1 | `64x64` | - | 0.370 ± 0.000 | 0.366 ± 0.001 | 0.504 ± 0.001 | 0.452 ± 0.001 | - | - |
| small | `eigh` | f64 | 1 | `16x16` | - | 0.025 ± 0.000 | 0.021 ± 0.000 | 0.022 ± 0.000 | 0.030 ± 0.000 | - | - |
| small | `eigh` | f64 | 1 | `2x2` | - | 0.006 ± 0.000 | 0.004 ± 0.000 | 0.005 ± 0.000 | 0.007 ± 0.000 | - | - |
| small | `eigh` | f64 | 1 | `32x32` | - | 0.064 ± 0.000 | 0.060 ± 0.000 | 0.071 ± 0.000 | 0.083 ± 0.000 | - | - |
| small | `eigh` | f64 | 1 | `4x4` | - | 0.009 ± 0.000 | 0.005 ± 0.000 | 0.007 ± 0.000 | 0.009 ± 0.000 | - | - |
| small | `eigh` | f64 | 1 | `8x8` | - | 0.012 ± 0.000 | 0.008 ± 0.000 | 0.010 ± 0.000 | 0.013 ± 0.000 | - | - |
| small | `einsum_ij_jk_ik` | f64 | 1 | `16x16` | - | 0.003 ± 0.000 | 0.006 ± 0.000 | 0.010 ± 0.000 | 0.096 ± 0.001 | - | - |
| small | `einsum_ij_jk_ik` | f64 | 1 | `2x2` | - | 0.003 ± 0.000 | 0.007 ± 0.000 | 0.009 ± 0.000 | 0.093 ± 0.001 | - | - |
| small | `einsum_ij_jk_ik` | f64 | 1 | `32x32` | - | 0.003 ± 0.000 | 0.007 ± 0.000 | 0.013 ± 0.000 | 0.097 ± 0.001 | - | - |
| small | `einsum_ij_jk_ik` | f64 | 1 | `4x4` | - | 0.003 ± 0.000 | 0.006 ± 0.000 | 0.009 ± 0.000 | 0.093 ± 0.001 | - | - |
| small | `einsum_ij_jk_ik` | f64 | 1 | `8x8` | - | 0.003 ± 0.000 | 0.006 ± 0.000 | 0.010 ± 0.000 | 0.096 ± 0.002 | - | - |
| small | `grad_sum_eigh_jvp` | f64 | 1 | `16x16` | - | 0.062 ± 0.000 | 0.050 ± 0.000 | 0.103 ± 0.002 | 0.027 ± 0.000 | - | - |
| small | `grad_sum_eigh_jvp` | f64 | 1 | `2x2` | - | 0.050 ± 0.000 | 0.021 ± 0.000 | 0.080 ± 0.001 | 0.008 ± 0.000 | - | - |
| small | `grad_sum_eigh_jvp` | f64 | 1 | `32x32` | - | 0.104 ± 0.001 | 0.119 ± 0.000 | 0.166 ± 0.003 | 0.086 ± 0.001 | - | - |
| small | `grad_sum_eigh_jvp` | f64 | 1 | `4x4` | - | 0.048 ± 0.000 | 0.023 ± 0.000 | 0.082 ± 0.001 | 0.009 ± 0.000 | - | - |
| small | `grad_sum_eigh_jvp` | f64 | 1 | `8x8` | - | 0.052 ± 0.000 | 0.030 ± 0.000 | 0.087 ± 0.001 | 0.011 ± 0.000 | - | - |
| small | `grad_sum_eigh_vjp` | f64 | 1 | `16x16` | - | 0.059 ± 0.000 | 0.049 ± 0.000 | 0.088 ± 0.001 | 0.028 ± 0.000 | - | - |
| small | `grad_sum_eigh_vjp` | f64 | 1 | `2x2` | - | 0.046 ± 0.000 | 0.020 ± 0.000 | 0.067 ± 0.001 | 0.008 ± 0.000 | - | - |
| small | `grad_sum_eigh_vjp` | f64 | 1 | `32x32` | - | 0.101 ± 0.000 | 0.117 ± 0.000 | 0.142 ± 0.001 | 0.088 ± 0.000 | - | - |
| small | `grad_sum_eigh_vjp` | f64 | 1 | `4x4` | - | 0.045 ± 0.000 | 0.023 ± 0.000 | 0.070 ± 0.000 | 0.010 ± 0.000 | - | - |
| small | `grad_sum_eigh_vjp` | f64 | 1 | `8x8` | - | 0.049 ± 0.000 | 0.029 ± 0.000 | 0.073 ± 0.000 | 0.011 ± 0.000 | - | - |
| small | `grad_sum_lu_jvp` | f64 | 1 | `16x16` | - | 0.142 ± 0.000 | 0.033 ± 0.000 | 0.141 ± 0.002 | 0.014 ± 0.000 | - | - |
| small | `grad_sum_lu_jvp` | f64 | 1 | `2x2` | - | 0.160 ± 0.000 | 0.027 ± 0.000 | 0.128 ± 0.001 | 0.009 ± 0.000 | - | - |
| small | `grad_sum_lu_jvp` | f64 | 1 | `32x32` | - | 0.160 ± 0.000 | 0.049 ± 0.000 | 0.178 ± 0.003 | 0.025 ± 0.000 | - | - |
| small | `grad_sum_lu_jvp` | f64 | 1 | `4x4` | - | 0.143 ± 0.000 | 0.027 ± 0.000 | 0.127 ± 0.002 | 0.010 ± 0.000 | - | - |
| small | `grad_sum_lu_jvp` | f64 | 1 | `8x8` | - | 0.156 ± 0.000 | 0.029 ± 0.000 | 0.129 ± 0.001 | 0.013 ± 0.000 | - | - |
| small | `grad_sum_lu_vjp` | f64 | 1 | `16x16` | - | 0.176 ± 0.013 | 0.031 ± 0.000 | 0.113 ± 0.001 | 0.012 ± 0.000 | - | - |
| small | `grad_sum_lu_vjp` | f64 | 1 | `2x2` | - | 0.162 ± 0.000 | 0.025 ± 0.000 | 0.103 ± 0.001 | 0.009 ± 0.000 | - | - |
| small | `grad_sum_lu_vjp` | f64 | 1 | `32x32` | - | 0.156 ± 0.000 | 0.048 ± 0.000 | 0.139 ± 0.000 | 0.026 ± 0.000 | - | - |
| small | `grad_sum_lu_vjp` | f64 | 1 | `4x4` | - | 0.144 ± 0.000 | 0.025 ± 0.000 | 0.105 ± 0.001 | 0.010 ± 0.000 | - | - |
| small | `grad_sum_lu_vjp` | f64 | 1 | `8x8` | - | 0.152 ± 0.000 | 0.027 ± 0.000 | 0.105 ± 0.001 | 0.012 ± 0.000 | - | - |
| small | `grad_sum_matmul_backward` | f64 | 1 | `16x16` | - | 0.022 ± 0.000 | 0.009 ± 0.000 | 0.031 ± 0.000 | 0.013 ± 0.000 | - | - |
| small | `grad_sum_matmul_backward` | f64 | 1 | `2x2` | - | 0.025 ± 0.000 | 0.008 ± 0.000 | 0.027 ± 0.000 | 0.008 ± 0.001 | - | - |
| small | `grad_sum_matmul_backward` | f64 | 1 | `32x32` | - | 0.023 ± 0.000 | 0.011 ± 0.000 | 0.039 ± 0.000 | 0.013 ± 0.002 | - | - |
| small | `grad_sum_matmul_backward` | f64 | 1 | `4x4` | - | 0.023 ± 0.000 | 0.008 ± 0.000 | 0.029 ± 0.000 | 0.009 ± 0.000 | - | - |
| small | `grad_sum_matmul_backward` | f64 | 1 | `8x8` | - | 0.024 ± 0.000 | 0.008 ± 0.000 | 0.028 ± 0.000 | 0.012 ± 0.000 | - | - |
| small | `grad_sum_qr_jvp` | f64 | 1 | `16x16` | - | 0.151 ± 0.000 | 0.043 ± 0.000 | 0.102 ± 0.001 | 0.013 ± 0.000 | - | - |
| small | `grad_sum_qr_jvp` | f64 | 1 | `2x2` | - | 0.171 ± 0.000 | 0.033 ± 0.000 | 0.093 ± 0.001 | 0.009 ± 0.000 | - | - |
| small | `grad_sum_qr_jvp` | f64 | 1 | `32x32` | - | 0.175 ± 0.000 | 0.070 ± 0.000 | 0.130 ± 0.001 | 0.033 ± 0.000 | - | - |
| small | `grad_sum_qr_jvp` | f64 | 1 | `4x4` | - | 0.157 ± 0.001 | 0.035 ± 0.000 | 0.092 ± 0.002 | 0.010 ± 0.000 | - | - |
| small | `grad_sum_qr_jvp` | f64 | 1 | `8x8` | - | 0.166 ± 0.000 | 0.038 ± 0.000 | 0.094 ± 0.001 | 0.012 ± 0.000 | - | - |
| small | `grad_sum_qr_vjp` | f64 | 1 | `16x16` | - | 0.150 ± 0.000 | 0.043 ± 0.000 | 0.104 ± 0.001 | 0.013 ± 0.000 | - | - |
| small | `grad_sum_qr_vjp` | f64 | 1 | `2x2` | - | 0.172 ± 0.000 | 0.034 ± 0.000 | 0.095 ± 0.001 | 0.009 ± 0.000 | - | - |
| small | `grad_sum_qr_vjp` | f64 | 1 | `32x32` | - | 0.173 ± 0.000 | 0.071 ± 0.000 | 0.131 ± 0.001 | 0.033 ± 0.000 | - | - |
| small | `grad_sum_qr_vjp` | f64 | 1 | `4x4` | - | 0.158 ± 0.000 | 0.035 ± 0.000 | 0.095 ± 0.001 | 0.010 ± 0.000 | - | - |
| small | `grad_sum_qr_vjp` | f64 | 1 | `8x8` | - | 0.165 ± 0.000 | 0.037 ± 0.000 | 0.096 ± 0.001 | 0.010 ± 0.000 | - | - |
| small | `grad_sum_solve_backward` | f64 | 1 | `16x16,rhs=1` | - | 0.051 ± 0.001 | 0.030 ± 0.000 | 0.047 ± 0.000 | 0.014 ± 0.000 | - | - |
| small | `grad_sum_solve_backward` | f64 | 1 | `2x2,rhs=1` | - | 0.042 ± 0.000 | 0.025 ± 0.000 | 0.043 ± 0.000 | 0.011 ± 0.000 | - | - |
| small | `grad_sum_solve_backward` | f64 | 1 | `32x32,rhs=1` | - | 0.052 ± 0.000 | 0.041 ± 0.000 | 0.053 ± 0.000 | 0.015 ± 0.000 | - | - |
| small | `grad_sum_solve_backward` | f64 | 1 | `4x4,rhs=1` | - | 0.044 ± 0.001 | 0.024 ± 0.000 | 0.044 ± 0.000 | 0.011 ± 0.000 | - | - |
| small | `grad_sum_solve_backward` | f64 | 1 | `8x8,rhs=1` | - | 0.049 ± 0.001 | 0.026 ± 0.000 | 0.045 ± 0.000 | 0.012 ± 0.000 | - | - |
| small | `grad_sum_solve_jvp` | f64 | 1 | `16x16,rhs=1` | - | 0.048 ± 0.003 | 0.021 ± 0.000 | 0.222 ± 0.002 | 0.012 ± 0.000 | - | - |
| small | `grad_sum_solve_jvp` | f64 | 1 | `2x2,rhs=1` | - | 0.032 ± 0.000 | 0.018 ± 0.000 | 0.212 ± 0.002 | 0.009 ± 0.000 | - | - |
| small | `grad_sum_solve_jvp` | f64 | 1 | `32x32,rhs=1` | - | 0.045 ± 0.000 | 0.027 ± 0.000 | 0.234 ± 0.001 | 0.012 ± 0.000 | - | - |
| small | `grad_sum_solve_jvp` | f64 | 1 | `4x4,rhs=1` | - | 0.034 ± 0.000 | 0.018 ± 0.000 | 0.217 ± 0.001 | 0.009 ± 0.000 | - | - |
| small | `grad_sum_solve_jvp` | f64 | 1 | `8x8,rhs=1` | - | 0.039 ± 0.000 | 0.019 ± 0.000 | 0.215 ± 0.002 | 0.010 ± 0.000 | - | - |
| small | `grad_sum_solve_vjp` | f64 | 1 | `16x16,rhs=1` | - | 0.044 ± 0.003 | 0.021 ± 0.000 | 0.095 ± 0.001 | 0.013 ± 0.000 | - | - |
| small | `grad_sum_solve_vjp` | f64 | 1 | `2x2,rhs=1` | - | 0.036 ± 0.000 | 0.017 ± 0.000 | 0.090 ± 0.001 | 0.010 ± 0.000 | - | - |
| small | `grad_sum_solve_vjp` | f64 | 1 | `32x32,rhs=1` | - | 0.047 ± 0.000 | 0.027 ± 0.000 | 0.109 ± 0.001 | 0.014 ± 0.000 | - | - |
| small | `grad_sum_solve_vjp` | f64 | 1 | `4x4,rhs=1` | - | 0.038 ± 0.000 | 0.017 ± 0.000 | 0.091 ± 0.001 | 0.010 ± 0.000 | - | - |
| small | `grad_sum_solve_vjp` | f64 | 1 | `8x8,rhs=1` | - | 0.043 ± 0.000 | 0.018 ± 0.000 | 0.091 ± 0.001 | 0.011 ± 0.000 | - | - |
| small | `grad_sum_svd_s_backward` | f64 | 1 | `16x16` | - | 0.063 ± 0.001 | 0.056 ± 0.000 | 0.071 ± 0.000 | 0.045 ± 0.000 | - | - |
| small | `grad_sum_svd_s_backward` | f64 | 1 | `2x2` | - | 0.039 ± 0.001 | 0.014 ± 0.000 | 0.031 ± 0.000 | 0.009 ± 0.000 | - | - |
| small | `grad_sum_svd_s_backward` | f64 | 1 | `32x32` | - | 0.139 ± 0.002 | 0.172 ± 0.000 | 0.170 ± 0.001 | 0.135 ± 0.000 | - | - |
| small | `grad_sum_svd_s_backward` | f64 | 1 | `4x4` | - | 0.039 ± 0.001 | 0.018 ± 0.000 | 0.034 ± 0.000 | 0.011 ± 0.000 | - | - |
| small | `grad_sum_svd_s_backward` | f64 | 1 | `8x8` | - | 0.045 ± 0.000 | 0.027 ± 0.000 | 0.044 ± 0.000 | 0.015 ± 0.000 | - | - |
| small | `grad_sum_svd_s_jvp` | f64 | 1 | `16x16` | - | 0.063 ± 0.000 | 0.057 ± 0.000 | 0.173 ± 0.003 | 0.044 ± 0.000 | - | - |
| small | `grad_sum_svd_s_jvp` | f64 | 1 | `2x2` | - | 0.035 ± 0.000 | 0.016 ± 0.000 | 0.122 ± 0.001 | 0.009 ± 0.000 | - | - |
| small | `grad_sum_svd_s_jvp` | f64 | 1 | `32x32` | - | 0.140 ± 0.000 | 0.173 ± 0.000 | 0.287 ± 0.003 | 0.133 ± 0.000 | - | - |
| small | `grad_sum_svd_s_jvp` | f64 | 1 | `4x4` | - | 0.037 ± 0.000 | 0.019 ± 0.000 | 0.125 ± 0.001 | 0.011 ± 0.000 | - | - |
| small | `grad_sum_svd_s_jvp` | f64 | 1 | `8x8` | - | 0.043 ± 0.000 | 0.028 ± 0.000 | 0.137 ± 0.001 | 0.015 ± 0.000 | - | - |
| small | `grad_sum_svd_s_vjp` | f64 | 1 | `16x16` | - | 0.052 ± 0.000 | 0.056 ± 0.000 | 0.118 ± 0.001 | 0.045 ± 0.000 | - | - |
| small | `grad_sum_svd_s_vjp` | f64 | 1 | `2x2` | - | 0.027 ± 0.000 | 0.014 ± 0.000 | 0.075 ± 0.001 | 0.010 ± 0.000 | - | - |
| small | `grad_sum_svd_s_vjp` | f64 | 1 | `32x32` | - | 0.129 ± 0.000 | 0.172 ± 0.000 | 0.220 ± 0.003 | 0.134 ± 0.001 | - | - |
| small | `grad_sum_svd_s_vjp` | f64 | 1 | `4x4` | - | 0.027 ± 0.000 | 0.018 ± 0.000 | 0.078 ± 0.001 | 0.012 ± 0.000 | - | - |
| small | `grad_sum_svd_s_vjp` | f64 | 1 | `8x8` | - | 0.033 ± 0.000 | 0.027 ± 0.000 | 0.088 ± 0.001 | 0.015 ± 0.000 | - | - |
| small | `matmul` | f64 | 1 | `16x16` | - | 0.002 ± 0.000 | 0.003 ± 0.000 | 0.002 ± 0.000 | 0.007 ± 0.000 | - | - |
| small | `matmul` | f64 | 1 | `2x2` | - | 0.002 ± 0.000 | 0.003 ± 0.000 | 0.002 ± 0.000 | 0.006 ± 0.000 | - | - |
| small | `matmul` | f64 | 1 | `32x32` | - | 0.003 ± 0.000 | 0.004 ± 0.000 | 0.005 ± 0.000 | 0.007 ± 0.000 | - | - |
| small | `matmul` | f64 | 1 | `4x4` | - | 0.002 ± 0.000 | 0.002 ± 0.000 | 0.002 ± 0.000 | 0.005 ± 0.000 | - | - |
| small | `matmul` | f64 | 1 | `64x64` | - | 0.008 ± 0.000 | 0.009 ± 0.000 | 0.023 ± 0.000 | 0.021 ± 0.001 | - | - |
| small | `matmul` | f64 | 1 | `8x8` | - | 0.002 ± 0.000 | 0.003 ± 0.000 | 0.002 ± 0.000 | 0.007 ± 0.000 | - | - |
| small | `qr` | f64 | 1 | `16x16` | - | 0.009 ± 0.000 | 0.007 ± 0.000 | 0.008 ± 0.000 | 0.013 ± 0.000 | - | - |
| small | `qr` | f64 | 1 | `2x2` | - | 0.006 ± 0.000 | 0.003 ± 0.000 | 0.004 ± 0.000 | 0.007 ± 0.000 | - | - |
| small | `qr` | f64 | 1 | `32x32` | - | 0.018 ± 0.000 | 0.016 ± 0.000 | 0.020 ± 0.000 | 0.024 ± 0.000 | - | - |
| small | `qr` | f64 | 1 | `4x4` | - | 0.006 ± 0.000 | 0.004 ± 0.000 | 0.004 ± 0.000 | 0.008 ± 0.000 | - | - |
| small | `qr` | f64 | 1 | `8x8` | - | 0.007 ± 0.000 | 0.005 ± 0.000 | 0.005 ± 0.000 | 0.009 ± 0.000 | - | - |
| small | `solve` | f64 | 1 | `16x16,rhs=1` | - | 0.009 ± 0.000 | 0.006 ± 0.000 | 0.013 ± 0.000 | 0.009 ± 0.000 | - | - |
| small | `solve` | f64 | 1 | `16x16,rhs=4` | - | 0.008 ± 0.000 | 0.006 ± 0.000 | 0.014 ± 0.000 | 0.009 ± 0.000 | - | - |
| small | `solve` | f64 | 1 | `2x2,rhs=1` | - | 0.006 ± 0.000 | 0.004 ± 0.000 | 0.012 ± 0.000 | 0.007 ± 0.000 | - | - |
| small | `solve` | f64 | 1 | `2x2,rhs=4` | - | 0.006 ± 0.000 | 0.004 ± 0.000 | 0.012 ± 0.000 | 0.006 ± 0.000 | - | - |
| small | `solve` | f64 | 1 | `32x32,rhs=1` | - | 0.012 ± 0.000 | 0.009 ± 0.000 | 0.018 ± 0.000 | 0.010 ± 0.000 | - | - |
| small | `solve` | f64 | 1 | `32x32,rhs=4` | - | 0.011 ± 0.000 | 0.009 ± 0.000 | 0.019 ± 0.000 | 0.012 ± 0.000 | - | - |
| small | `solve` | f64 | 1 | `4x4,rhs=1` | - | 0.008 ± 0.000 | 0.004 ± 0.000 | 0.011 ± 0.000 | 0.006 ± 0.000 | - | - |
| small | `solve` | f64 | 1 | `4x4,rhs=4` | - | 0.006 ± 0.000 | 0.004 ± 0.000 | 0.011 ± 0.000 | 0.007 ± 0.000 | - | - |
| small | `solve` | f64 | 1 | `8x8,rhs=1` | - | 0.008 ± 0.000 | 0.005 ± 0.000 | 0.012 ± 0.000 | 0.007 ± 0.000 | - | - |
| small | `solve` | f64 | 1 | `8x8,rhs=4` | - | 0.007 ± 0.000 | 0.005 ± 0.000 | 0.012 ± 0.000 | 0.008 ± 0.000 | - | - |
| small | `svd` | f64 | 1 | `16x16` | - | 0.035 ± 0.000 | 0.031 ± 0.000 | 0.043 ± 0.000 | 0.048 ± 0.000 | - | - |
| small | `svd` | f64 | 1 | `2x2` | - | 0.008 ± 0.000 | 0.005 ± 0.000 | 0.007 ± 0.000 | 0.010 ± 0.000 | - | - |
| small | `svd` | f64 | 1 | `32x32` | - | 0.110 ± 0.000 | 0.106 ± 0.000 | 0.139 ± 0.000 | 0.134 ± 0.000 | - | - |
| small | `svd` | f64 | 1 | `4x4` | - | 0.011 ± 0.000 | 0.007 ± 0.000 | 0.009 ± 0.000 | 0.012 ± 0.000 | - | - |
| small | `svd` | f64 | 1 | `8x8` | - | 0.017 ± 0.000 | 0.012 ± 0.000 | 0.017 ± 0.000 | 0.019 ± 0.000 | - | - |

## Cross-Backend Spread Audit

Rows with a successful cell more than 10x faster than the slowest successful cell are flagged for operation-specific review. This cross-backend spread check is a warning, not a correctness verdict.

- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=1, shape=`16x16xbatch16 (native batch layout)`): `tenferro-eager` is 18.0x faster than the slowest successful cell (`jax-cpu`, 0.097 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=1, shape=`16x16xbatch16 (native batch layout)`): `tenferro-trace` is 16.4x faster than the slowest successful cell (`jax-cpu`, 0.097 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=1, shape=`2x2xbatch1024 (native batch layout)`): `tenferro-eager` is 29.9x faster than the slowest successful cell (`jax-cpu`, 0.096 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=1, shape=`2x2xbatch1024 (native batch layout)`): `tenferro-trace` is 26.0x faster than the slowest successful cell (`jax-cpu`, 0.096 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=1, shape=`2x2xbatch16 (native batch layout)`): `tenferro-eager` is 38.4x faster than the slowest successful cell (`jax-cpu`, 0.095 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=1, shape=`2x2xbatch16 (native batch layout)`): `tenferro-trace` is 32.8x faster than the slowest successful cell (`jax-cpu`, 0.095 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=1, shape=`2x2xbatch256 (native batch layout)`): `tenferro-eager` is 45.1x faster than the slowest successful cell (`jax-cpu`, 0.096 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=1, shape=`2x2xbatch256 (native batch layout)`): `tenferro-trace` is 34.1x faster than the slowest successful cell (`jax-cpu`, 0.096 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=1, shape=`2x2xbatch64 (native batch layout)`): `tenferro-eager` is 52.1x faster than the slowest successful cell (`jax-cpu`, 0.096 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=1, shape=`2x2xbatch64 (native batch layout)`): `tenferro-trace` is 36.7x faster than the slowest successful cell (`jax-cpu`, 0.096 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=1, shape=`4x4xbatch16 (native batch layout)`): `tenferro-eager` is 40.6x faster than the slowest successful cell (`jax-cpu`, 0.096 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=1, shape=`4x4xbatch16 (native batch layout)`): `tenferro-trace` is 33.2x faster than the slowest successful cell (`jax-cpu`, 0.096 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=1, shape=`4x4xbatch256 (native batch layout)`): `tenferro-eager` is 13.8x faster than the slowest successful cell (`jax-cpu`, 0.096 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=1, shape=`4x4xbatch256 (native batch layout)`): `tenferro-trace` is 13.9x faster than the slowest successful cell (`jax-cpu`, 0.096 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=1, shape=`4x4xbatch64 (native batch layout)`): `tenferro-eager` is 31.1x faster than the slowest successful cell (`jax-cpu`, 0.096 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=1, shape=`4x4xbatch64 (native batch layout)`): `tenferro-trace` is 26.5x faster than the slowest successful cell (`jax-cpu`, 0.096 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=1, shape=`8x8xbatch16 (native batch layout)`): `tenferro-eager` is 24.6x faster than the slowest successful cell (`jax-cpu`, 0.097 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/batched_matmul_ikb_kjb_ijb` (f64, threads=1, shape=`8x8xbatch16 (native batch layout)`): `tenferro-trace` is 20.8x faster than the slowest successful cell (`jax-cpu`, 0.097 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/grad_sum_batched_matmul_backward` (f64, threads=1, shape=`8x8xbatch1024 (native batch layout)`): `tenferro-eager` is 10.2x faster than the slowest successful cell (`pytorch-cpu`, 4.682 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/grad_sum_batched_matmul_backward` (f64, threads=1, shape=`8x8xbatch1024 (native batch layout)`): `tenferro-trace` is 10.8x faster than the slowest successful cell (`pytorch-cpu`, 4.682 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/grad_sum_batched_matmul_backward` (f64, threads=1, shape=`8x8xbatch16 (native batch layout)`): `jax-cpu` is 10.1x faster than the slowest successful cell (`pytorch-cpu`, 0.143 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/grad_sum_batched_matmul_backward` (f64, threads=1, shape=`8x8xbatch256 (native batch layout)`): `tenferro-trace` is 10.7x faster than the slowest successful cell (`pytorch-cpu`, 1.216 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `batched/grad_sum_batched_matmul_backward` (f64, threads=1, shape=`8x8xbatch64 (native batch layout)`): `tenferro-trace` is 10.5x faster than the slowest successful cell (`pytorch-cpu`, 0.360 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/einsum_ij_jk_ik` (f64, threads=1, shape=`16x16`): `tenferro-eager` is 37.2x faster than the slowest successful cell (`jax-cpu`, 0.096 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/einsum_ij_jk_ik` (f64, threads=1, shape=`16x16`): `tenferro-trace` is 14.8x faster than the slowest successful cell (`jax-cpu`, 0.096 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/einsum_ij_jk_ik` (f64, threads=1, shape=`2x2`): `tenferro-eager` is 33.5x faster than the slowest successful cell (`jax-cpu`, 0.093 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/einsum_ij_jk_ik` (f64, threads=1, shape=`2x2`): `tenferro-trace` is 14.3x faster than the slowest successful cell (`jax-cpu`, 0.093 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/einsum_ij_jk_ik` (f64, threads=1, shape=`32x32`): `tenferro-eager` is 29.5x faster than the slowest successful cell (`jax-cpu`, 0.097 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/einsum_ij_jk_ik` (f64, threads=1, shape=`32x32`): `tenferro-trace` is 13.4x faster than the slowest successful cell (`jax-cpu`, 0.097 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/einsum_ij_jk_ik` (f64, threads=1, shape=`4x4`): `tenferro-eager` is 33.1x faster than the slowest successful cell (`jax-cpu`, 0.093 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/einsum_ij_jk_ik` (f64, threads=1, shape=`4x4`): `tenferro-trace` is 15.2x faster than the slowest successful cell (`jax-cpu`, 0.093 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/einsum_ij_jk_ik` (f64, threads=1, shape=`8x8`): `tenferro-eager` is 32.2x faster than the slowest successful cell (`jax-cpu`, 0.096 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/einsum_ij_jk_ik` (f64, threads=1, shape=`8x8`): `tenferro-trace` is 15.2x faster than the slowest successful cell (`jax-cpu`, 0.096 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_lu_jvp` (f64, threads=1, shape=`16x16`): `jax-cpu` is 10.2x faster than the slowest successful cell (`tenferro-eager`, 0.142 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_lu_jvp` (f64, threads=1, shape=`2x2`): `jax-cpu` is 17.0x faster than the slowest successful cell (`tenferro-eager`, 0.160 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_lu_jvp` (f64, threads=1, shape=`4x4`): `jax-cpu` is 14.9x faster than the slowest successful cell (`tenferro-eager`, 0.143 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_lu_jvp` (f64, threads=1, shape=`8x8`): `jax-cpu` is 11.8x faster than the slowest successful cell (`tenferro-eager`, 0.156 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_lu_vjp` (f64, threads=1, shape=`16x16`): `jax-cpu` is 14.5x faster than the slowest successful cell (`tenferro-eager`, 0.176 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_lu_vjp` (f64, threads=1, shape=`2x2`): `jax-cpu` is 17.6x faster than the slowest successful cell (`tenferro-eager`, 0.162 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_lu_vjp` (f64, threads=1, shape=`4x4`): `jax-cpu` is 14.2x faster than the slowest successful cell (`tenferro-eager`, 0.144 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_lu_vjp` (f64, threads=1, shape=`8x8`): `jax-cpu` is 13.1x faster than the slowest successful cell (`tenferro-eager`, 0.152 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_qr_jvp` (f64, threads=1, shape=`16x16`): `jax-cpu` is 11.8x faster than the slowest successful cell (`tenferro-eager`, 0.151 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_qr_jvp` (f64, threads=1, shape=`2x2`): `jax-cpu` is 18.8x faster than the slowest successful cell (`tenferro-eager`, 0.171 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_qr_jvp` (f64, threads=1, shape=`4x4`): `jax-cpu` is 16.3x faster than the slowest successful cell (`tenferro-eager`, 0.157 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_qr_jvp` (f64, threads=1, shape=`8x8`): `jax-cpu` is 14.0x faster than the slowest successful cell (`tenferro-eager`, 0.166 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_qr_vjp` (f64, threads=1, shape=`16x16`): `jax-cpu` is 11.8x faster than the slowest successful cell (`tenferro-eager`, 0.150 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_qr_vjp` (f64, threads=1, shape=`2x2`): `jax-cpu` is 19.8x faster than the slowest successful cell (`tenferro-eager`, 0.172 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_qr_vjp` (f64, threads=1, shape=`4x4`): `jax-cpu` is 15.6x faster than the slowest successful cell (`tenferro-eager`, 0.158 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_qr_vjp` (f64, threads=1, shape=`8x8`): `jax-cpu` is 16.6x faster than the slowest successful cell (`tenferro-eager`, 0.165 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_solve_jvp` (f64, threads=1, shape=`16x16,rhs=1`): `jax-cpu` is 18.7x faster than the slowest successful cell (`pytorch-cpu`, 0.222 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_solve_jvp` (f64, threads=1, shape=`16x16,rhs=1`): `tenferro-trace` is 10.6x faster than the slowest successful cell (`pytorch-cpu`, 0.222 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_solve_jvp` (f64, threads=1, shape=`2x2,rhs=1`): `jax-cpu` is 23.5x faster than the slowest successful cell (`pytorch-cpu`, 0.212 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_solve_jvp` (f64, threads=1, shape=`2x2,rhs=1`): `tenferro-trace` is 12.0x faster than the slowest successful cell (`pytorch-cpu`, 0.212 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_solve_jvp` (f64, threads=1, shape=`32x32,rhs=1`): `jax-cpu` is 18.9x faster than the slowest successful cell (`pytorch-cpu`, 0.234 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_solve_jvp` (f64, threads=1, shape=`4x4,rhs=1`): `jax-cpu` is 23.7x faster than the slowest successful cell (`pytorch-cpu`, 0.217 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_solve_jvp` (f64, threads=1, shape=`4x4,rhs=1`): `tenferro-trace` is 12.2x faster than the slowest successful cell (`pytorch-cpu`, 0.217 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_solve_jvp` (f64, threads=1, shape=`8x8,rhs=1`): `jax-cpu` is 22.1x faster than the slowest successful cell (`pytorch-cpu`, 0.215 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_solve_jvp` (f64, threads=1, shape=`8x8,rhs=1`): `tenferro-trace` is 11.6x faster than the slowest successful cell (`pytorch-cpu`, 0.215 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_svd_s_jvp` (f64, threads=1, shape=`2x2`): `jax-cpu` is 13.3x faster than the slowest successful cell (`pytorch-cpu`, 0.122 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `small/grad_sum_svd_s_jvp` (f64, threads=1, shape=`4x4`): `jax-cpu` is 10.9x faster than the slowest successful cell (`pytorch-cpu`, 0.125 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.

## Physical Bound Audit

This independent check derives minimum logical bytes from dtype and shape for materializing public API operations, plus conservative operation FLOPs for reductions, Frobenius norms, matrix products, triangular solves, and recognized dense linalg families. Decorated shapes (`->`, `rhs=`, and `+`) are parsed explicitly. Operations whose touched region cannot be inferred conservatively from the reported shape are left unmodeled. It assumes at most 100 GB/s and 50 GFLOP/s per requested CPU thread, capped at 1000 GB/s and 3200 GFLOP/s. A cell more than 10x faster than the resulting lower bound is flagged. These deliberately generous ceilings are a sanity screen, not a performance gate.

No cell exceeded the conservative physical bound by more than 10x.
