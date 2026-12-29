# Einsum Benchmark Results

- Suite: `cpu/einsum`
- Target profile: `evo2-zen5-16c`
- Suite file: `benchmarks/cpu/einsum.yaml`
- Run metadata: `data/results/evo2-zen5-16c/cpu/einsum/20261229_045751/run.yaml`
- Timestamp: `2026-12-28T19:57:51.667721+00:00`

Latest run: `./scripts/run_all.sh 8`.

This file is generated from one suite run under `data/results/evo2-zen5-16c/cpu/einsum/20261229_045751`.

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

## Julia / OMEinsum.jl Backend

- Julia: version `1.13.4`, OMEinsum.jl `0.9.4`, BLAS provider `LBTConfig([ILP64] libopenblas64_.so)`, probe threads `8`

- `omeinsum-jl` (mode `omeinsum_path` in the log/report) always
  executes the instance's precomputed `opt_flops`/`opt_size` path via
  `OMEinsum.DynamicEinCode` pairwise contractions; OMEinsum's own
  contraction-order optimizer is never invoked, so the comparison
  against tenferro/PyTorch/JAX (which also use the precomputed path)
  stays fair.
- `JULIA_NUM_THREADS` also pins `LinearAlgebra.BLAS.set_num_threads`,
  matching the BLAS thread pinning used by the other CPU backends.
- Julia is column-major like tenferro-rs, so the einsum runner uses
  `format_string_colmajor` / `shapes_colmajor` directly with no
  PyTorch/JAX-style layout reconstruction.
- OMEinsum dispatches its pairwise contractions to Julia's own BLAS
  (libblastrampoline, OpenBLAS by default; the provider that ran is
  reported above). When that differs from the provider tenferro-rs and
  PyTorch link against, matmul-shaped rows partly compare BLAS
  implementations rather than einsum-runtime overhead; read them
  together with the recorded providers. `docs/einsum-suite.md` records
  the measured OMEinsum-over-its-own-BLAS overhead.

## Threads: 8

Logs:

- `data/results/evo2-zen5-16c/cpu/einsum/20261229_045751/jax_cpu_t8_20261229_045751.log`
- `data/results/evo2-zen5-16c/cpu/einsum/20261229_045751/julia_omeinsum_t8_20261229_045751.log`
- `data/results/evo2-zen5-16c/cpu/einsum/20261229_045751/pytorch_cpu_t8_20261229_045751.log`
- `data/results/evo2-zen5-16c/cpu/einsum/20261229_045751/tenferro_eager_t8_20261229_045751.log`
- `data/results/evo2-zen5-16c/cpu/einsum/20261229_045751/tenferro_trace_t8_20261229_045751.log`

#### Strategy: opt_flops

Median ± IQR (ms). JULIA_NUM_THREADS=8, OMP_NUM_THREADS=8, RAYON_NUM_THREADS=8.

| Instance | tenferro-rs trace mode (ms) | tenferro-rs eager mode (ms) | PyTorch Python (ms) | JAX Python (XLA CPU dot) (ms) | OMEinsum.jl OpenBLAS (ms) |
|---|---:|---:|---:|---:|---:|
| bin_batched_matmul_b32_m128_n128_k128 | 0.276 ± 0.002 | **0.268 ± 0.006** | 0.509 ± 0.004 | 1.301 ± 0.194 | 5.871 ± 3.877 |
| bin_batched_matmul_b32_m64_n64_k64 | 0.092 ± 0.000 | **0.088 ± 0.001** | 0.093 ± 0.002 | 0.682 ± 0.010 | 0.422 ± 3.071 |
| bin_batched_outer_product_compact_j16_k16_o64_t64 | 0.094 ± 0.000 | 0.090 ± 0.000 | **0.033 ± 0.001** | 0.304 ± 0.090 | 1.588 ± 1.266 |
| bin_batched_outer_product_noncompact_j16_k16_o64_t64 | 0.075 ± 0.001 | 0.089 ± 0.003 | **0.034 ± 0.001** | 0.226 ± 0.064 | 4.145 ± 2.465 |
| bin_elementwise_mul_2048x2048 | 0.189 ± 0.004 | **0.186 ± 0.007** | 1.798 ± 0.227 | 3.412 ± 0.181 | 9.418 ± 0.462 |
| bin_elementwise_mul_512x512 | 0.023 ± 0.000 | **0.017 ± 0.001** | 0.024 ± 0.001 | 0.196 ± 0.091 | 0.086 ± 0.344 |
| bin_matmul_1024 | **3.131 ± 0.010** | 3.133 ± 0.008 | 21.094 ± 0.494 | 7.787 ± 0.630 | 34.379 ± 2.599 |
| bin_matmul_256 | 0.062 ± 0.001 | **0.058 ± 0.000** | 0.411 ± 0.003 | 0.290 ± 0.053 | 0.400 ± 0.028 |
| bin_omeinsum_batched_matmul_8x8_batch_4 | 0.009 ± 0.000 | **0.004 ± 0.000** | 0.020 ± 0.001 | 0.108 ± 0.003 | 0.011 ± 0.001 |
| bin_omeinsum_high_d_12x12_contract_4_batch_4 | 0.027 ± 0.000 | **0.020 ± 0.001** | 0.094 ± 0.001 | 0.155 ± 0.026 | 0.054 ± 0.023 |
| bin_omeinsum_matmul_10x10 | 0.015 ± 0.001 | **0.008 ± 0.000** | 0.019 ± 0.001 | 0.067 ± 0.005 | 0.018 ± 0.002 |
| bin_outer_product_4096 | 4.627 ± 0.458 | 5.793 ± 0.360 | **4.280 ± 0.502** | 8.261 ± 0.375 | 238.621 ± 56.393 |
| bin_permuted_r4_abcd_dbef_acef_d32 | **3.752 ± 0.018** | 3.764 ± 0.017 | 10.550 ± 0.149 | 9.116 ± 0.354 | 27.867 ± 6.637 |
| gm_queen5_5_3.wcsp | 1213.526 ± 3.438 | 1230.207 ± 3.858 | **1069.552 ± 5.664** | 1369.782 ± 6.897 | 5440.998 ± 39.576 |
| lm_batch_likelihood_brackets_4_4d | 5.257 ± 0.067 | 7.105 ± 0.051 | **4.745 ± 0.024** | 14.788 ± 2.692 | 21.456 ± 8.697 |
| lm_batch_likelihood_sentence_3_12d | **6.148 ± 0.039** | 9.851 ± 0.434 | 21.886 ± 0.636 | 19.625 ± 4.235 | 30.391 ± 3.517 |
| lm_batch_likelihood_sentence_4_4d | 5.985 ± 0.067 | 7.309 ± 0.073 | **5.256 ± 0.024** | 15.468 ± 0.740 | 16.570 ± 5.012 |
| nary_matmul_chain_64 | 0.021 ± 0.001 | **0.016 ± 0.000** | 0.033 ± 0.001 | 0.092 ± 0.010 | 0.068 ± 0.010 |
| str_matrix_chain_multiplication_100 | **1.441 ± 0.021** | 1.731 ± 0.119 | 3.591 ± 0.098 | 5.200 ± 0.121 | 8.160 ± 0.306 |
| str_mps_varying_inner_product_200 | **5.452 ± 0.069** | 6.867 ± 0.040 | 10.432 ± 0.114 | 15.043 ± 0.184 | 19.716 ± 4.370 |
| str_nw_mera_closed_120 | **156.952 ± 0.587** | 193.102 ± 7.669 | 312.311 ± 2.453 | 296.053 ± 19.583 | 455.192 ± 8.863 |
| str_nw_mera_open_26 | **179.273 ± 3.003** | 203.105 ± 0.921 | 192.699 ± 1.082 | 248.611 ± 7.357 | 614.971 ± 25.267 |
| tensornetwork_permutation_focus_step409_316 | **58.810 ± 1.015** | 133.323 ± 2.856 | 123.854 ± 0.530 | 534.398 ± 84.349 | 287.169 ± 32.867 |
| tensornetwork_permutation_light_415 | **60.007 ± 0.661** | 91.376 ± 1.140 | 122.008 ± 0.417 | 488.369 ± 68.733 | 284.512 ± 11.378 |

#### Strategy: opt_size

Median ± IQR (ms). JULIA_NUM_THREADS=8, OMP_NUM_THREADS=8, RAYON_NUM_THREADS=8.

| Instance | tenferro-rs trace mode (ms) | tenferro-rs eager mode (ms) | PyTorch Python (ms) | JAX Python (XLA CPU dot) (ms) | OMEinsum.jl OpenBLAS (ms) |
|---|---:|---:|---:|---:|---:|
| bin_batched_matmul_b32_m128_n128_k128 | 0.276 ± 0.002 | **0.268 ± 0.006** | 0.509 ± 0.004 | 1.301 ± 0.194 | 5.871 ± 3.877 |
| bin_batched_matmul_b32_m64_n64_k64 | 0.092 ± 0.000 | **0.088 ± 0.001** | 0.093 ± 0.002 | 0.682 ± 0.010 | 0.422 ± 3.071 |
| bin_batched_outer_product_compact_j16_k16_o64_t64 | 0.094 ± 0.000 | 0.090 ± 0.000 | **0.033 ± 0.001** | 0.304 ± 0.090 | 1.588 ± 1.266 |
| bin_batched_outer_product_noncompact_j16_k16_o64_t64 | 0.075 ± 0.001 | 0.089 ± 0.003 | **0.034 ± 0.001** | 0.226 ± 0.064 | 4.145 ± 2.465 |
| bin_elementwise_mul_2048x2048 | 0.189 ± 0.004 | **0.186 ± 0.007** | 1.798 ± 0.227 | 3.412 ± 0.181 | 9.418 ± 0.462 |
| bin_elementwise_mul_512x512 | 0.023 ± 0.000 | **0.017 ± 0.001** | 0.024 ± 0.001 | 0.196 ± 0.091 | 0.086 ± 0.344 |
| bin_matmul_1024 | **3.131 ± 0.010** | 3.133 ± 0.008 | 21.094 ± 0.494 | 7.787 ± 0.630 | 34.379 ± 2.599 |
| bin_matmul_256 | 0.062 ± 0.001 | **0.058 ± 0.000** | 0.411 ± 0.003 | 0.290 ± 0.053 | 0.400 ± 0.028 |
| bin_omeinsum_batched_matmul_8x8_batch_4 | 0.009 ± 0.000 | **0.004 ± 0.000** | 0.020 ± 0.001 | 0.108 ± 0.003 | 0.011 ± 0.001 |
| bin_omeinsum_high_d_12x12_contract_4_batch_4 | 0.027 ± 0.000 | **0.020 ± 0.001** | 0.094 ± 0.001 | 0.155 ± 0.026 | 0.054 ± 0.023 |
| bin_omeinsum_matmul_10x10 | 0.015 ± 0.001 | **0.008 ± 0.000** | 0.019 ± 0.001 | 0.067 ± 0.005 | 0.018 ± 0.002 |
| bin_outer_product_4096 | 4.627 ± 0.458 | 5.793 ± 0.360 | **4.280 ± 0.502** | 8.261 ± 0.375 | 238.621 ± 56.393 |
| bin_permuted_r4_abcd_dbef_acef_d32 | **3.752 ± 0.018** | 3.764 ± 0.017 | 10.550 ± 0.149 | 9.116 ± 0.354 | 27.867 ± 6.637 |
| gm_queen5_5_3.wcsp | **308.269 ± 1.874** | 311.671 ± 6.690 | 468.938 ± 3.504 | 520.733 ± 18.936 | 1945.705 ± 30.174 |
| lm_batch_likelihood_brackets_4_4d | 5.422 ± 0.044 | 6.910 ± 0.053 | **4.960 ± 0.031** | 11.877 ± 0.427 | 19.797 ± 9.591 |
| lm_batch_likelihood_sentence_3_12d | **7.062 ± 0.053** | 11.694 ± 0.365 | 10.333 ± 0.043 | 21.933 ± 2.801 | 43.345 ± 18.416 |
| lm_batch_likelihood_sentence_4_4d | 5.156 ± 0.054 | 7.202 ± 0.073 | **5.136 ± 0.033** | 11.723 ± 0.545 | 17.352 ± 10.224 |
| nary_matmul_chain_64 | 0.021 ± 0.001 | **0.016 ± 0.000** | 0.033 ± 0.001 | 0.092 ± 0.010 | 0.068 ± 0.010 |
| str_matrix_chain_multiplication_100 | **1.665 ± 0.055** | 1.937 ± 0.159 | 3.590 ± 0.142 | 5.312 ± 0.086 | 7.382 ± 1.427 |
| str_mps_varying_inner_product_200 | **7.240 ± 0.077** | 7.664 ± 0.063 | 10.262 ± 0.045 | 14.246 ± 0.302 | 17.691 ± 1.162 |
| str_nw_mera_closed_120 | 217.464 ± 0.966 | **183.311 ± 2.589** | 242.872 ± 1.172 | 218.768 ± 5.377 | 356.785 ± 14.763 |
| str_nw_mera_open_26 | **182.872 ± 4.493** | 202.601 ± 1.159 | 190.263 ± 0.604 | 251.582 ± 8.012 | 561.822 ± 26.366 |
| tensornetwork_permutation_focus_step409_316 | **58.810 ± 1.015** | 133.323 ± 2.856 | 123.854 ± 0.530 | 534.398 ± 84.349 | 287.169 ± 32.867 |
| tensornetwork_permutation_light_415 | **60.007 ± 0.661** | 91.376 ± 1.140 | 122.008 ± 0.417 | 488.369 ± 68.733 | 284.512 ± 11.378 |
