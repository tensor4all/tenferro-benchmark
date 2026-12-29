# CPU Einsum Benchmark Results

- Target profile: `evo2-zen5-16c`
- tenferro-rs commit: `99666418ed3522d8b4369101ccf3826fdb006a39`
- Benchmark commit: `47ca37719f06c673a46a8f43f6b7cfe4cd7f9f11`

Generated from the explicit runs below; each section retains its own provenance and thread settings.

## Threads: 1

Source report: `data/results/evo2-zen5-16c/cpu/einsum/20261229_034422/report.md`.


- Suite: `cpu/einsum`
- Target profile: `evo2-zen5-16c`
- Suite file: `benchmarks/cpu/einsum.yaml`
- Run metadata: `data/results/evo2-zen5-16c/cpu/einsum/20261229_034422/run.yaml`
- Timestamp: `2026-12-28T18:44:22.858395+00:00`

Latest run: `./scripts/run_all.sh 1`.

This file is generated from one suite run under `data/results/evo2-zen5-16c/cpu/einsum/20261229_034422`.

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

### Julia / OMEinsum.jl Backend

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


Logs:

- `data/results/evo2-zen5-16c/cpu/einsum/20261229_034422/jax_cpu_t1_20261229_034422.log`
- `data/results/evo2-zen5-16c/cpu/einsum/20261229_034422/julia_omeinsum_t1_20261229_034422.log`
- `data/results/evo2-zen5-16c/cpu/einsum/20261229_034422/pytorch_cpu_t1_20261229_034422.log`
- `data/results/evo2-zen5-16c/cpu/einsum/20261229_034422/tenferro_eager_t1_20261229_034422.log`
- `data/results/evo2-zen5-16c/cpu/einsum/20261229_034422/tenferro_trace_t1_20261229_034422.log`

##### Strategy: opt_flops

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

##### Strategy: opt_size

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

## Threads: 4

Source report: `data/results/evo2-zen5-16c/cpu/einsum/20261229_042749/report.md`.


- Suite: `cpu/einsum`
- Target profile: `evo2-zen5-16c`
- Suite file: `benchmarks/cpu/einsum.yaml`
- Run metadata: `data/results/evo2-zen5-16c/cpu/einsum/20261229_042749/run.yaml`
- Timestamp: `2026-12-28T19:27:49.936811+00:00`

Latest run: `./scripts/run_all.sh 4`.

This file is generated from one suite run under `data/results/evo2-zen5-16c/cpu/einsum/20261229_042749`.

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

### Julia / OMEinsum.jl Backend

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


Logs:

- `data/results/evo2-zen5-16c/cpu/einsum/20261229_042749/jax_cpu_t4_20261229_042749.log`
- `data/results/evo2-zen5-16c/cpu/einsum/20261229_042749/julia_omeinsum_t4_20261229_042749.log`
- `data/results/evo2-zen5-16c/cpu/einsum/20261229_042749/pytorch_cpu_t4_20261229_042749.log`
- `data/results/evo2-zen5-16c/cpu/einsum/20261229_042749/tenferro_eager_t4_20261229_042749.log`
- `data/results/evo2-zen5-16c/cpu/einsum/20261229_042749/tenferro_trace_t4_20261229_042749.log`

##### Strategy: opt_flops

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

##### Strategy: opt_size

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

## Threads: 8

Source report: `data/results/evo2-zen5-16c/cpu/einsum/20261229_045751/report.md`.


- Suite: `cpu/einsum`
- Target profile: `evo2-zen5-16c`
- Suite file: `benchmarks/cpu/einsum.yaml`
- Run metadata: `data/results/evo2-zen5-16c/cpu/einsum/20261229_045751/run.yaml`
- Timestamp: `2026-12-28T19:57:51.667721+00:00`

Latest run: `./scripts/run_all.sh 8`.

This file is generated from one suite run under `data/results/evo2-zen5-16c/cpu/einsum/20261229_045751`.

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

### Julia / OMEinsum.jl Backend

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


Logs:

- `data/results/evo2-zen5-16c/cpu/einsum/20261229_045751/jax_cpu_t8_20261229_045751.log`
- `data/results/evo2-zen5-16c/cpu/einsum/20261229_045751/julia_omeinsum_t8_20261229_045751.log`
- `data/results/evo2-zen5-16c/cpu/einsum/20261229_045751/pytorch_cpu_t8_20261229_045751.log`
- `data/results/evo2-zen5-16c/cpu/einsum/20261229_045751/tenferro_eager_t8_20261229_045751.log`
- `data/results/evo2-zen5-16c/cpu/einsum/20261229_045751/tenferro_trace_t8_20261229_045751.log`

##### Strategy: opt_flops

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

##### Strategy: opt_size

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
