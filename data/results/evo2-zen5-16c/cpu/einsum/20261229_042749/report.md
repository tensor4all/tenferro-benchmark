# Einsum Benchmark Results

- Suite: `cpu/einsum`
- Target profile: `evo2-zen5-16c`
- Suite file: `benchmarks/cpu/einsum.yaml`
- Run metadata: `data/results/evo2-zen5-16c/cpu/einsum/20261229_042749/run.yaml`
- Timestamp: `2026-12-28T19:27:49.936811+00:00`

Latest run: `./scripts/run_all.sh 4`.

This file is generated from one suite run under `data/results/evo2-zen5-16c/cpu/einsum/20261229_042749`.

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

## Julia / OMEinsum.jl Backend

- Julia: version `1.13.4`, OMEinsum.jl `0.9.4`, BLAS provider `LBTConfig([ILP64] libopenblas64_.so)`, probe threads `4`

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

## Threads: 4

Logs:

- `data/results/evo2-zen5-16c/cpu/einsum/20261229_042749/jax_cpu_t4_20261229_042749.log`
- `data/results/evo2-zen5-16c/cpu/einsum/20261229_042749/julia_omeinsum_t4_20261229_042749.log`
- `data/results/evo2-zen5-16c/cpu/einsum/20261229_042749/pytorch_cpu_t4_20261229_042749.log`
- `data/results/evo2-zen5-16c/cpu/einsum/20261229_042749/tenferro_eager_t4_20261229_042749.log`
- `data/results/evo2-zen5-16c/cpu/einsum/20261229_042749/tenferro_trace_t4_20261229_042749.log`

#### Strategy: opt_flops

Median ± IQR (ms). JULIA_NUM_THREADS=4, OMP_NUM_THREADS=4, RAYON_NUM_THREADS=4.

| Instance | tenferro-rs trace mode (ms) | tenferro-rs eager mode (ms) | PyTorch Python (ms) | JAX Python (XLA CPU dot) (ms) | OMEinsum.jl OpenBLAS (ms) |
|---|---:|---:|---:|---:|---:|
| bin_batched_matmul_b32_m128_n128_k128 | 0.458 ± 0.005 | **0.457 ± 0.003** | 0.975 ± 0.006 | 1.189 ± 0.052 | 4.614 ± 1.096 |
| bin_batched_matmul_b32_m64_n64_k64 | 0.091 ± 0.001 | **0.086 ± 0.001** | 0.158 ± 0.003 | 0.685 ± 0.010 | 0.808 ± 0.633 |
| bin_batched_outer_product_compact_j16_k16_o64_t64 | 0.171 ± 0.001 | 0.168 ± 0.003 | **0.047 ± 0.001** | 0.303 ± 0.127 | 1.632 ± 0.437 |
| bin_batched_outer_product_noncompact_j16_k16_o64_t64 | 0.139 ± 0.002 | 0.169 ± 0.000 | **0.046 ± 0.001** | 0.244 ± 0.125 | 3.346 ± 2.416 |
| bin_elementwise_mul_2048x2048 | 0.381 ± 0.008 | **0.374 ± 0.012** | 2.492 ± 0.213 | 3.375 ± 0.391 | 8.696 ± 0.572 |
| bin_elementwise_mul_512x512 | 0.034 ± 0.000 | **0.030 ± 0.002** | 0.036 ± 0.003 | 0.171 ± 0.082 | 0.086 ± 0.355 |
| bin_matmul_1024 | **6.127 ± 0.011** | 6.147 ± 0.016 | 46.229 ± 0.271 | 13.607 ± 0.878 | 39.578 ± 2.331 |
| bin_matmul_256 | 0.109 ± 0.001 | **0.103 ± 0.001** | 0.613 ± 0.002 | 0.317 ± 0.097 | 0.451 ± 0.017 |
| bin_omeinsum_batched_matmul_8x8_batch_4 | 0.009 ± 0.000 | **0.004 ± 0.000** | 0.020 ± 0.001 | 0.107 ± 0.007 | 0.010 ± 0.001 |
| bin_omeinsum_high_d_12x12_contract_4_batch_4 | 0.026 ± 0.001 | **0.020 ± 0.000** | 0.094 ± 0.001 | 0.157 ± 0.020 | 0.034 ± 0.002 |
| bin_omeinsum_matmul_10x10 | 0.015 ± 0.000 | **0.008 ± 0.000** | 0.019 ± 0.000 | 0.068 ± 0.009 | 0.017 ± 0.001 |
| bin_outer_product_4096 | 8.502 ± 0.057 | 8.742 ± 0.344 | **7.057 ± 0.134** | 7.995 ± 0.203 | 456.629 ± 87.336 |
| bin_permuted_r4_abcd_dbef_acef_d32 | 6.907 ± 0.026 | **6.746 ± 0.019** | 26.762 ± 2.259 | 15.063 ± 0.584 | 29.873 ± 3.573 |
| gm_queen5_5_3.wcsp | 1755.135 ± 14.131 | 1932.096 ± 8.960 | 1571.331 ± 4.266 | **1342.173 ± 13.304** | 5493.630 ± 40.933 |
| lm_batch_likelihood_brackets_4_4d | 7.151 ± 0.044 | 9.255 ± 0.171 | **6.864 ± 0.040** | 11.874 ± 0.349 | 19.694 ± 10.826 |
| lm_batch_likelihood_sentence_3_12d | **10.198 ± 0.026** | 14.631 ± 0.689 | 28.806 ± 0.501 | 23.519 ± 4.465 | 34.680 ± 7.687 |
| lm_batch_likelihood_sentence_4_4d | 7.822 ± 0.041 | 9.657 ± 0.120 | **7.435 ± 0.037** | 11.914 ± 0.156 | 19.212 ± 6.120 |
| nary_matmul_chain_64 | 0.020 ± 0.000 | **0.016 ± 0.000** | 0.041 ± 0.001 | 0.089 ± 0.017 | 0.068 ± 0.020 |
| str_matrix_chain_multiplication_100 | **1.978 ± 0.010** | 2.211 ± 0.022 | 4.947 ± 0.015 | 4.945 ± 0.201 | 8.811 ± 1.315 |
| str_mps_varying_inner_product_200 | **5.552 ± 0.079** | 6.664 ± 0.040 | 12.332 ± 0.057 | 15.122 ± 0.264 | 19.532 ± 1.710 |
| str_nw_mera_closed_120 | **248.611 ± 0.747** | 260.663 ± 1.362 | 471.837 ± 1.056 | 437.432 ± 5.478 | 543.146 ± 10.816 |
| str_nw_mera_open_26 | **228.651 ± 2.352** | 248.974 ± 2.019 | 298.470 ± 0.876 | 345.870 ± 4.505 | 692.631 ± 3.127 |
| tensornetwork_permutation_focus_step409_316 | **87.203 ± 1.679** | 114.658 ± 3.334 | 213.145 ± 0.364 | 738.685 ± 57.504 | 296.726 ± 17.065 |
| tensornetwork_permutation_light_415 | 86.690 ± 2.449 | **73.302 ± 0.331** | 207.142 ± 0.180 | 715.456 ± 47.364 | 299.283 ± 9.953 |

#### Strategy: opt_size

Median ± IQR (ms). JULIA_NUM_THREADS=4, OMP_NUM_THREADS=4, RAYON_NUM_THREADS=4.

| Instance | tenferro-rs trace mode (ms) | tenferro-rs eager mode (ms) | PyTorch Python (ms) | JAX Python (XLA CPU dot) (ms) | OMEinsum.jl OpenBLAS (ms) |
|---|---:|---:|---:|---:|---:|
| bin_batched_matmul_b32_m128_n128_k128 | 0.458 ± 0.005 | **0.457 ± 0.003** | 0.975 ± 0.006 | 1.189 ± 0.052 | 4.614 ± 1.096 |
| bin_batched_matmul_b32_m64_n64_k64 | 0.091 ± 0.001 | **0.086 ± 0.001** | 0.158 ± 0.003 | 0.685 ± 0.010 | 0.808 ± 0.633 |
| bin_batched_outer_product_compact_j16_k16_o64_t64 | 0.171 ± 0.001 | 0.168 ± 0.003 | **0.047 ± 0.001** | 0.303 ± 0.127 | 1.632 ± 0.437 |
| bin_batched_outer_product_noncompact_j16_k16_o64_t64 | 0.139 ± 0.002 | 0.169 ± 0.000 | **0.046 ± 0.001** | 0.244 ± 0.125 | 3.346 ± 2.416 |
| bin_elementwise_mul_2048x2048 | 0.381 ± 0.008 | **0.374 ± 0.012** | 2.492 ± 0.213 | 3.375 ± 0.391 | 8.696 ± 0.572 |
| bin_elementwise_mul_512x512 | 0.034 ± 0.000 | **0.030 ± 0.002** | 0.036 ± 0.003 | 0.171 ± 0.082 | 0.086 ± 0.355 |
| bin_matmul_1024 | **6.127 ± 0.011** | 6.147 ± 0.016 | 46.229 ± 0.271 | 13.607 ± 0.878 | 39.578 ± 2.331 |
| bin_matmul_256 | 0.109 ± 0.001 | **0.103 ± 0.001** | 0.613 ± 0.002 | 0.317 ± 0.097 | 0.451 ± 0.017 |
| bin_omeinsum_batched_matmul_8x8_batch_4 | 0.009 ± 0.000 | **0.004 ± 0.000** | 0.020 ± 0.001 | 0.107 ± 0.007 | 0.010 ± 0.001 |
| bin_omeinsum_high_d_12x12_contract_4_batch_4 | 0.026 ± 0.001 | **0.020 ± 0.000** | 0.094 ± 0.001 | 0.157 ± 0.020 | 0.034 ± 0.002 |
| bin_omeinsum_matmul_10x10 | 0.015 ± 0.000 | **0.008 ± 0.000** | 0.019 ± 0.000 | 0.068 ± 0.009 | 0.017 ± 0.001 |
| bin_outer_product_4096 | 8.502 ± 0.057 | 8.742 ± 0.344 | **7.057 ± 0.134** | 7.995 ± 0.203 | 456.629 ± 87.336 |
| bin_permuted_r4_abcd_dbef_acef_d32 | 6.907 ± 0.026 | **6.746 ± 0.019** | 26.762 ± 2.259 | 15.063 ± 0.584 | 29.873 ± 3.573 |
| gm_queen5_5_3.wcsp | **444.560 ± 2.646** | 491.493 ± 2.915 | 702.904 ± 1.187 | 599.224 ± 13.008 | 1979.622 ± 30.270 |
| lm_batch_likelihood_brackets_4_4d | **7.323 ± 0.044** | 8.932 ± 0.172 | 7.371 ± 0.032 | 11.967 ± 0.293 | 23.248 ± 22.471 |
| lm_batch_likelihood_sentence_3_12d | **11.667 ± 0.086** | 18.233 ± 0.361 | 16.731 ± 0.087 | 26.365 ± 1.284 | 56.190 ± 24.066 |
| lm_batch_likelihood_sentence_4_4d | **6.909 ± 0.036** | 9.288 ± 0.083 | 7.927 ± 0.050 | 12.032 ± 0.223 | 18.444 ± 18.123 |
| nary_matmul_chain_64 | 0.020 ± 0.000 | **0.016 ± 0.000** | 0.041 ± 0.001 | 0.089 ± 0.017 | 0.068 ± 0.020 |
| str_matrix_chain_multiplication_100 | **2.192 ± 0.020** | 2.444 ± 0.149 | 4.919 ± 0.011 | 5.048 ± 0.085 | 7.883 ± 1.492 |
| str_mps_varying_inner_product_200 | **7.298 ± 0.055** | 8.092 ± 0.076 | 12.241 ± 0.036 | 14.533 ± 0.208 | 17.749 ± 1.648 |
| str_nw_mera_closed_120 | 251.280 ± 0.466 | **224.259 ± 1.763** | 387.920 ± 0.546 | 361.237 ± 9.942 | 450.368 ± 14.261 |
| str_nw_mera_open_26 | **232.885 ± 2.111** | 265.414 ± 2.537 | 303.975 ± 0.763 | 357.397 ± 4.888 | 647.072 ± 20.383 |
| tensornetwork_permutation_focus_step409_316 | **87.203 ± 1.679** | 114.658 ± 3.334 | 213.145 ± 0.364 | 738.685 ± 57.504 | 296.726 ± 17.065 |
| tensornetwork_permutation_light_415 | 86.690 ± 2.449 | **73.302 ± 0.331** | 207.142 ± 0.180 | 715.456 ± 47.364 | 299.283 ± 9.953 |
