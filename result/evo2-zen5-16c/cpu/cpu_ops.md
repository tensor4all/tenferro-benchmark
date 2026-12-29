# CPU Benchmark Results

- Target profile: `evo2-zen5-16c`
- tenferro-rs commit: `99666418ed3522d8b4369101ccf3826fdb006a39`
- Benchmark commit: `47ca37719f06c673a46a8f43f6b7cfe4cd7f9f11`

Generated from the explicit runs below; each section retains its own provenance and thread settings.

## Threads: 1

Source report: `data/results/evo2-zen5-16c/cpu/einsum/20261229_034422/cpu_ops_report.md`.


- Suite: `cpu/cpu_ops`
- Target profile: `evo2-zen5-16c`
- Suite file: `benchmarks/cpu/einsum.yaml`
- Run metadata: `data/results/evo2-zen5-16c/cpu/einsum/20261229_034422/run.yaml`
- Timestamp: `2026-12-28T18:44:22.858395+00:00`

Latest run: `./scripts/run_all.sh 1`.

This file is generated from one CPU ops run under `data/results/evo2-zen5-16c/cpu/einsum/20261229_034422`.

- tenferro-rs commit: `99666418ed3522d8b4369101ccf3826fdb006a39`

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
  - linked BLAS/LAPACK libs: `/home/shinaoka/work/evo2-weekly-2026-12-28/checkout/.venv/lib/python3.12/site-packages/torch/lib/libgomp.so.1`
- JAX: dot backend `xla_cpu`, version `0.10.1`, jaxlib `0.10.1`, default backend `cpu`, LAPACK provider `none_detected`


- CSV: `data/results/evo2-zen5-16c/cpu/einsum/20261229_034422/cpu_ops_t1_20261229_034422.csv`

### CPU Benchmark Items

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

### Cross-Backend Spread Audit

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

### Physical Bound Audit

This independent check derives minimum logical bytes from dtype and shape for materializing public API operations, plus conservative operation FLOPs for reductions, Frobenius norms, matrix products, triangular solves, and recognized dense linalg families. Decorated shapes (`->`, `rhs=`, and `+`) are parsed explicitly. Operations whose touched region cannot be inferred conservatively from the reported shape are left unmodeled. It assumes at most 100 GB/s and 50 GFLOP/s per requested CPU thread, capped at 1000 GB/s and 3200 GFLOP/s. A cell more than 10x faster than the resulting lower bound is flagged. These deliberately generous ceilings are a sanity screen, not a performance gate.

No cell exceeded the conservative physical bound by more than 10x.

## Threads: 4

Source report: `data/results/evo2-zen5-16c/cpu/einsum/20261229_042749/cpu_ops_report.md`.


- Suite: `cpu/cpu_ops`
- Target profile: `evo2-zen5-16c`
- Suite file: `benchmarks/cpu/einsum.yaml`
- Run metadata: `data/results/evo2-zen5-16c/cpu/einsum/20261229_042749/run.yaml`
- Timestamp: `2026-12-28T19:27:49.936811+00:00`

Latest run: `./scripts/run_all.sh 4`.

This file is generated from one CPU ops run under `data/results/evo2-zen5-16c/cpu/einsum/20261229_042749`.

- tenferro-rs commit: `99666418ed3522d8b4369101ccf3826fdb006a39`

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
  - linked BLAS/LAPACK libs: `/home/shinaoka/work/evo2-weekly-2026-12-28/checkout/.venv/lib/python3.12/site-packages/torch/lib/libgomp.so.1`
- JAX: dot backend `xla_cpu`, version `0.10.1`, jaxlib `0.10.1`, default backend `cpu`, LAPACK provider `none_detected`


- CSV: `data/results/evo2-zen5-16c/cpu/einsum/20261229_042749/cpu_ops_t4_20261229_042749.csv`

### CPU Benchmark Items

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

### Cross-Backend Spread Audit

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

### Physical Bound Audit

This independent check derives minimum logical bytes from dtype and shape for materializing public API operations, plus conservative operation FLOPs for reductions, Frobenius norms, matrix products, triangular solves, and recognized dense linalg families. Decorated shapes (`->`, `rhs=`, and `+`) are parsed explicitly. Operations whose touched region cannot be inferred conservatively from the reported shape are left unmodeled. It assumes at most 100 GB/s and 50 GFLOP/s per requested CPU thread, capped at 1000 GB/s and 3200 GFLOP/s. A cell more than 10x faster than the resulting lower bound is flagged. These deliberately generous ceilings are a sanity screen, not a performance gate.

No cell exceeded the conservative physical bound by more than 10x.

## Threads: 8

Source report: `data/results/evo2-zen5-16c/cpu/einsum/20261229_045751/cpu_ops_report.md`.


- Suite: `cpu/cpu_ops`
- Target profile: `evo2-zen5-16c`
- Suite file: `benchmarks/cpu/einsum.yaml`
- Run metadata: `data/results/evo2-zen5-16c/cpu/einsum/20261229_045751/run.yaml`
- Timestamp: `2026-12-28T19:57:51.667721+00:00`

Latest run: `./scripts/run_all.sh 8`.

This file is generated from one CPU ops run under `data/results/evo2-zen5-16c/cpu/einsum/20261229_045751`.

- tenferro-rs commit: `99666418ed3522d8b4369101ccf3826fdb006a39`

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
  - linked BLAS/LAPACK libs: `/home/shinaoka/work/evo2-weekly-2026-12-28/checkout/.venv/lib/python3.12/site-packages/torch/lib/libgomp.so.1`
- JAX: dot backend `xla_cpu`, version `0.10.1`, jaxlib `0.10.1`, default backend `cpu`, LAPACK provider `none_detected`


- CSV: `data/results/evo2-zen5-16c/cpu/einsum/20261229_045751/cpu_ops_t8_20261229_045751.csv`

### CPU Benchmark Items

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

### Cross-Backend Spread Audit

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

### Physical Bound Audit

This independent check derives minimum logical bytes from dtype and shape for materializing public API operations, plus conservative operation FLOPs for reductions, Frobenius norms, matrix products, triangular solves, and recognized dense linalg families. Decorated shapes (`->`, `rhs=`, and `+`) are parsed explicitly. Operations whose touched region cannot be inferred conservatively from the reported shape are left unmodeled. It assumes at most 100 GB/s and 50 GFLOP/s per requested CPU thread, capped at 1000 GB/s and 3200 GFLOP/s. A cell more than 10x faster than the resulting lower bound is flagged. These deliberately generous ceilings are a sanity screen, not a performance gate.

No cell exceeded the conservative physical bound by more than 10x.
