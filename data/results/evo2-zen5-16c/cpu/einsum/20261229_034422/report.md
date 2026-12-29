# Einsum Benchmark Results

- Suite: `cpu/einsum`
- Target profile: `evo2-zen5-16c`
- Suite file: `benchmarks/cpu/einsum.yaml`
- Run metadata: `data/results/evo2-zen5-16c/cpu/einsum/20261229_034422/run.yaml`
- Timestamp: `2026-12-28T18:44:22.858395+00:00`

Latest run: `./scripts/run_all.sh 1`.

This file is generated from one suite run under `data/results/evo2-zen5-16c/cpu/einsum/20261229_034422`.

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

## Julia / OMEinsum.jl Backend

- Julia: version `1.13.4`, OMEinsum.jl `0.9.4`, BLAS provider `LBTConfig([ILP64] libopenblas64_.so)`, probe threads `1`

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

## Threads: 1

Logs:

- `data/results/evo2-zen5-16c/cpu/einsum/20261229_034422/jax_cpu_t1_20261229_034422.log`
- `data/results/evo2-zen5-16c/cpu/einsum/20261229_034422/julia_omeinsum_t1_20261229_034422.log`
- `data/results/evo2-zen5-16c/cpu/einsum/20261229_034422/pytorch_cpu_t1_20261229_034422.log`
- `data/results/evo2-zen5-16c/cpu/einsum/20261229_034422/tenferro_eager_t1_20261229_034422.log`
- `data/results/evo2-zen5-16c/cpu/einsum/20261229_034422/tenferro_trace_t1_20261229_034422.log`

#### Strategy: opt_flops

Median ± IQR (ms). JULIA_NUM_THREADS=1, OMP_NUM_THREADS=1, RAYON_NUM_THREADS=1.

| Instance | tenferro-rs trace mode (ms) | tenferro-rs eager mode (ms) | PyTorch Python (ms) | JAX Python (XLA CPU dot) (ms) | OMEinsum.jl OpenBLAS (ms) |
|---|---:|---:|---:|---:|---:|
| bin_batched_matmul_b32_m128_n128_k128 | **1.543 ± 0.004** | 1.551 ± 0.004 | 3.800 ± 0.010 | 3.534 ± 0.005 | 5.923 ± 1.444 |
| bin_batched_matmul_b32_m64_n64_k64 | 0.212 ± 0.001 | **0.208 ± 0.001** | 0.559 ± 0.003 | 0.678 ± 0.007 | 0.432 ± 0.842 |
| bin_batched_outer_product_compact_j16_k16_o64_t64 | 0.652 ± 0.009 | 0.634 ± 0.014 | **0.120 ± 0.001** | 0.422 ± 0.102 | 1.529 ± 0.670 |
| bin_batched_outer_product_noncompact_j16_k16_o64_t64 | 0.857 ± 0.006 | 0.653 ± 0.004 | **0.142 ± 0.001** | 0.422 ± 0.112 | 3.232 ± 3.895 |
| bin_elementwise_mul_2048x2048 | 1.363 ± 0.016 | **1.325 ± 0.013** | 7.747 ± 0.101 | 10.032 ± 0.279 | 8.823 ± 2.348 |
| bin_elementwise_mul_512x512 | 0.078 ± 0.000 | **0.073 ± 0.000** | 0.105 ± 0.003 | 0.221 ± 0.118 | 0.100 ± 0.329 |
| bin_matmul_1024 | 23.683 ± 0.009 | **23.534 ± 0.021** | 110.220 ± 5.149 | 52.196 ± 0.023 | 67.171 ± 5.331 |
| bin_matmul_256 | 0.400 ± 0.003 | **0.379 ± 0.003** | 1.385 ± 0.005 | 0.954 ± 0.020 | 0.789 ± 0.410 |
| bin_omeinsum_batched_matmul_8x8_batch_4 | 0.009 ± 0.000 | **0.004 ± 0.000** | 0.020 ± 0.000 | 0.109 ± 0.003 | 0.011 ± 0.001 |
| bin_omeinsum_high_d_12x12_contract_4_batch_4 | 0.025 ± 0.000 | **0.019 ± 0.001** | 0.094 ± 0.002 | 0.146 ± 0.035 | 0.034 ± 0.001 |
| bin_omeinsum_matmul_10x10 | 0.012 ± 0.000 | **0.005 ± 0.000** | 0.019 ± 0.000 | 0.065 ± 0.006 | 0.018 ± 0.001 |
| bin_outer_product_4096 | 32.764 ± 1.219 | 31.996 ± 0.773 | **25.578 ± 0.754** | 27.572 ± 0.142 | 363.297 ± 106.565 |
| bin_permuted_r4_abcd_dbef_acef_d32 | **25.457 ± 0.026** | 25.884 ± 0.020 | 68.331 ± 1.150 | 54.997 ± 0.257 | 53.201 ± 5.034 |
| gm_queen5_5_3.wcsp | 5000.672 ± 42.366 | 4247.703 ± 18.726 | 5113.730 ± 52.799 | **3586.288 ± 36.760** | 6152.497 ± 71.829 |
| lm_batch_likelihood_brackets_4_4d | 16.918 ± 0.073 | 24.411 ± 0.321 | 23.946 ± 0.154 | **11.751 ± 0.035** | 27.476 ± 44.963 |
| lm_batch_likelihood_sentence_3_12d | **35.038 ± 0.105** | 48.977 ± 1.590 | 77.285 ± 0.365 | 65.488 ± 0.258 | 70.125 ± 44.593 |
| lm_batch_likelihood_sentence_4_4d | 19.515 ± 0.054 | 25.817 ± 0.221 | 27.110 ± 0.116 | **13.454 ± 0.040** | 20.746 ± 8.829 |
| nary_matmul_chain_64 | 0.024 ± 0.000 | **0.017 ± 0.000** | 0.052 ± 0.000 | 0.092 ± 0.014 | 0.045 ± 0.020 |
| str_matrix_chain_multiplication_100 | 5.752 ± 0.020 | **5.699 ± 0.020** | 13.122 ± 0.019 | 11.842 ± 0.043 | 12.432 ± 0.517 |
| str_mps_varying_inner_product_200 | **9.122 ± 0.013** | 9.660 ± 0.050 | 19.187 ± 0.052 | 18.834 ± 0.107 | 20.573 ± 0.904 |
| str_nw_mera_closed_120 | **745.475 ± 1.570** | 757.619 ± 2.082 | 1575.170 ± 3.059 | 1729.953 ± 7.155 | 1211.113 ± 8.329 |
| str_nw_mera_open_26 | **567.339 ± 1.498** | 766.902 ± 2.009 | 986.089 ± 2.013 | 1374.974 ± 4.725 | 1177.416 ± 36.282 |
| tensornetwork_permutation_focus_step409_316 | **184.718 ± 2.628** | 309.132 ± 5.351 | 719.264 ± 2.947 | 655.183 ± 90.205 | 432.664 ± 9.188 |
| tensornetwork_permutation_light_415 | **182.225 ± 1.179** | 218.227 ± 6.567 | 687.537 ± 2.440 | 1023.763 ± 92.178 | 430.783 ± 8.795 |

#### Strategy: opt_size

Median ± IQR (ms). JULIA_NUM_THREADS=1, OMP_NUM_THREADS=1, RAYON_NUM_THREADS=1.

| Instance | tenferro-rs trace mode (ms) | tenferro-rs eager mode (ms) | PyTorch Python (ms) | JAX Python (XLA CPU dot) (ms) | OMEinsum.jl OpenBLAS (ms) |
|---|---:|---:|---:|---:|---:|
| bin_batched_matmul_b32_m128_n128_k128 | **1.543 ± 0.004** | 1.551 ± 0.004 | 3.800 ± 0.010 | 3.534 ± 0.005 | 5.923 ± 1.444 |
| bin_batched_matmul_b32_m64_n64_k64 | 0.212 ± 0.001 | **0.208 ± 0.001** | 0.559 ± 0.003 | 0.678 ± 0.007 | 0.432 ± 0.842 |
| bin_batched_outer_product_compact_j16_k16_o64_t64 | 0.652 ± 0.009 | 0.634 ± 0.014 | **0.120 ± 0.001** | 0.422 ± 0.102 | 1.529 ± 0.670 |
| bin_batched_outer_product_noncompact_j16_k16_o64_t64 | 0.857 ± 0.006 | 0.653 ± 0.004 | **0.142 ± 0.001** | 0.422 ± 0.112 | 3.232 ± 3.895 |
| bin_elementwise_mul_2048x2048 | 1.363 ± 0.016 | **1.325 ± 0.013** | 7.747 ± 0.101 | 10.032 ± 0.279 | 8.823 ± 2.348 |
| bin_elementwise_mul_512x512 | 0.078 ± 0.000 | **0.073 ± 0.000** | 0.105 ± 0.003 | 0.221 ± 0.118 | 0.100 ± 0.329 |
| bin_matmul_1024 | 23.683 ± 0.009 | **23.534 ± 0.021** | 110.220 ± 5.149 | 52.196 ± 0.023 | 67.171 ± 5.331 |
| bin_matmul_256 | 0.400 ± 0.003 | **0.379 ± 0.003** | 1.385 ± 0.005 | 0.954 ± 0.020 | 0.789 ± 0.410 |
| bin_omeinsum_batched_matmul_8x8_batch_4 | 0.009 ± 0.000 | **0.004 ± 0.000** | 0.020 ± 0.000 | 0.109 ± 0.003 | 0.011 ± 0.001 |
| bin_omeinsum_high_d_12x12_contract_4_batch_4 | 0.025 ± 0.000 | **0.019 ± 0.001** | 0.094 ± 0.002 | 0.146 ± 0.035 | 0.034 ± 0.001 |
| bin_omeinsum_matmul_10x10 | 0.012 ± 0.000 | **0.005 ± 0.000** | 0.019 ± 0.000 | 0.065 ± 0.006 | 0.018 ± 0.001 |
| bin_outer_product_4096 | 32.764 ± 1.219 | 31.996 ± 0.773 | **25.578 ± 0.754** | 27.572 ± 0.142 | 363.297 ± 106.565 |
| bin_permuted_r4_abcd_dbef_acef_d32 | **25.457 ± 0.026** | 25.884 ± 0.020 | 68.331 ± 1.150 | 54.997 ± 0.257 | 53.201 ± 5.034 |
| gm_queen5_5_3.wcsp | **1420.873 ± 7.439** | 1564.504 ± 4.059 | 2089.304 ± 21.404 | 1508.979 ± 5.128 | 2329.952 ± 29.679 |
| lm_batch_likelihood_brackets_4_4d | 19.352 ± 0.066 | 23.155 ± 0.139 | 25.888 ± 0.059 | **12.734 ± 0.046** | 32.558 ± 13.434 |
| lm_batch_likelihood_sentence_3_12d | **37.713 ± 0.314** | 60.124 ± 2.135 | 77.456 ± 0.202 | 62.498 ± 0.467 | 83.423 ± 40.159 |
| lm_batch_likelihood_sentence_4_4d | 17.506 ± 0.036 | 25.248 ± 0.161 | 27.787 ± 0.041 | **12.756 ± 0.055** | 21.432 ± 12.078 |
| nary_matmul_chain_64 | 0.024 ± 0.000 | **0.017 ± 0.000** | 0.052 ± 0.000 | 0.092 ± 0.014 | 0.045 ± 0.020 |
| str_matrix_chain_multiplication_100 | 6.286 ± 0.111 | **6.194 ± 0.010** | 13.298 ± 0.030 | 11.747 ± 0.034 | 12.555 ± 0.711 |
| str_mps_varying_inner_product_200 | 11.840 ± 0.034 | **11.684 ± 0.077** | 17.513 ± 0.061 | 17.702 ± 0.124 | 17.512 ± 1.349 |
| str_nw_mera_closed_120 | 697.822 ± 1.784 | **677.968 ± 1.911** | 1310.065 ± 2.353 | 1466.222 ± 5.546 | 1056.119 ± 20.550 |
| str_nw_mera_open_26 | **578.591 ± 2.724** | 770.761 ± 2.026 | 1004.138 ± 1.171 | 1420.748 ± 4.618 | 1140.312 ± 40.582 |
| tensornetwork_permutation_focus_step409_316 | **184.718 ± 2.628** | 309.132 ± 5.351 | 719.264 ± 2.947 | 655.183 ± 90.205 | 432.664 ± 9.188 |
| tensornetwork_permutation_light_415 | **182.225 ± 1.179** | 218.227 ± 6.567 | 687.537 ± 2.440 | 1023.763 ± 92.178 | 430.783 ± 8.795 |
