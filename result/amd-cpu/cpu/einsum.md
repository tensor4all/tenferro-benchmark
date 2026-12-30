# CPU Einsum Benchmark Results

- Target profile: `amd-cpu`
- tenferro-rs commit: `99666418ed3522d8b4369101ccf3826fdb006a39`
- Benchmark commit: `67ff54bf243d39d5f3ff9253ded701fd1e06d6e1`

Generated from the explicit runs below; each section retains its own provenance and thread settings.

## Threads: 1

Source report: `data/results/amd-cpu/cpu/einsum/20261230_175201/report.md`.


- Suite: `cpu/einsum`
- Target profile: `amd-cpu`
- Suite file: `benchmarks/cpu/einsum.yaml`
- Run metadata: `data/results/amd-cpu/cpu/einsum/20261230_175201/run.yaml`
- Timestamp: `2026-12-30T17:52:01.364930+00:00`

Latest run: `./scripts/run_all.sh 1`.

This file is generated from one suite run under `data/results/amd-cpu/cpu/einsum/20261230_175201`.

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

### Julia / OMEinsum.jl Backend

- Julia: version `1.13.6`, OMEinsum.jl `0.9.4`, BLAS provider `LBTConfig([ILP64] libopenblas64_.so)`, probe threads `1`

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

- `data/results/amd-cpu/cpu/einsum/20261230_175201/jax_cpu_t1_20261230_175201.log`
- `data/results/amd-cpu/cpu/einsum/20261230_175201/julia_omeinsum_t1_20261230_175201.log`
- `data/results/amd-cpu/cpu/einsum/20261230_175201/pytorch_cpu_t1_20261230_175201.log`
- `data/results/amd-cpu/cpu/einsum/20261230_175201/tenferro_eager_t1_20261230_175201.log`
- `data/results/amd-cpu/cpu/einsum/20261230_175201/tenferro_trace_t1_20261230_175201.log`

##### Strategy: opt_flops

Median ± IQR (ms). JULIA_NUM_THREADS=1, OMP_NUM_THREADS=1, RAYON_NUM_THREADS=1.

| Instance | tenferro-rs trace mode (ms) | tenferro-rs eager mode (ms) | PyTorch Python (ms) | JAX Python (XLA CPU dot) (ms) | OMEinsum.jl OpenBLAS (ms) |
|---|---:|---:|---:|---:|---:|
| bin_batched_matmul_b32_m128_n128_k128 | 1.489 ± 0.092 | 1.513 ± 0.045 | **1.427 ± 0.059** | 3.876 ± 0.079 | 6.652 ± 3.683 |
| bin_batched_matmul_b32_m64_n64_k64 | **0.191 ± 0.020** | 0.202 ± 0.021 | 0.229 ± 0.032 | 0.746 ± 0.029 | 0.664 ± 0.207 |
| bin_batched_outer_product_compact_j16_k16_o64_t64 | 0.433 ± 0.035 | 0.440 ± 0.014 | **0.342 ± 0.028** | 0.531 ± 0.037 | 0.618 ± 2.258 |
| bin_batched_outer_product_noncompact_j16_k16_o64_t64 | 0.781 ± 0.024 | 0.445 ± 0.024 | **0.344 ± 0.023** | 0.530 ± 0.030 | 3.199 ± 2.730 |
| bin_elementwise_mul_2048x2048 | **1.394 ± 0.032** | 1.496 ± 0.050 | 11.939 ± 0.283 | 14.747 ± 0.167 | 13.024 ± 1.805 |
| bin_elementwise_mul_512x512 | 0.224 ± 0.008 | **0.203 ± 0.009** | 0.238 ± 0.018 | 0.514 ± 0.029 | 0.229 ± 0.437 |
| bin_matmul_1024 | 23.178 ± 0.204 | 23.251 ± 0.190 | **21.433 ± 0.501** | 54.840 ± 0.372 | 48.060 ± 5.680 |
| bin_matmul_256 | 0.373 ± 0.031 | **0.359 ± 0.020** | 0.384 ± 0.036 | 1.076 ± 0.035 | 0.740 ± 0.070 |
| bin_omeinsum_batched_matmul_8x8_batch_4 | 0.013 ± 0.001 | **0.005 ± 0.003** | 0.021 ± 0.005 | 0.111 ± 0.020 | 0.008 ± 0.001 |
| bin_omeinsum_high_d_12x12_contract_4_batch_4 | 0.024 ± 0.005 | **0.020 ± 0.001** | 0.072 ± 0.001 | 0.176 ± 0.029 | 0.030 ± 0.002 |
| bin_omeinsum_matmul_10x10 | 0.011 ± 0.000 | **0.005 ± 0.001** | 0.016 ± 0.000 | 0.072 ± 0.011 | 0.014 ± 0.001 |
| bin_outer_product_4096 | 44.165 ± 0.995 | 44.248 ± 0.729 | **37.944 ± 0.249** | 39.336 ± 0.906 | 273.176 ± 36.298 |
| bin_permuted_r4_abcd_dbef_acef_d32 | **24.904 ± 0.434** | 25.413 ± 0.145 | 33.057 ± 0.360 | 59.703 ± 0.568 | 43.780 ± 6.404 |
| gm_queen5_5_3.wcsp | 4918.622 ± 75.679 | **4043.017 ± 109.280** | 4345.331 ± 27.744 | 4730.401 ± 46.452 | 6506.089 ± 64.906 |
| lm_batch_likelihood_brackets_4_4d | 17.050 ± 0.154 | 24.145 ± 0.307 | 21.345 ± 0.395 | **15.355 ± 0.287** | 30.074 ± 17.450 |
| lm_batch_likelihood_sentence_3_12d | 32.047 ± 0.290 | 55.623 ± 4.947 | **26.216 ± 0.347** | 75.514 ± 1.576 | 59.221 ± 7.275 |
| lm_batch_likelihood_sentence_4_4d | 19.536 ± 0.209 | 26.212 ± 0.708 | 25.045 ± 0.210 | **18.689 ± 0.157** | 28.357 ± 2.575 |
| nary_matmul_chain_64 | 0.023 ± 0.003 | **0.018 ± 0.001** | 0.037 ± 0.009 | 0.131 ± 0.014 | 0.047 ± 0.031 |
| str_matrix_chain_multiplication_100 | **6.762 ± 0.270** | 6.787 ± 0.363 | 7.211 ± 0.447 | 15.225 ± 1.539 | 12.615 ± 0.453 |
| str_mps_varying_inner_product_200 | 10.338 ± 0.193 | 8.956 ± 0.134 | **8.575 ± 0.263** | 21.596 ± 0.187 | 17.781 ± 7.600 |
| str_nw_mera_closed_120 | **744.626 ± 10.051** | 778.842 ± 7.780 | 1032.780 ± 14.334 | 2070.755 ± 15.770 | 1284.342 ± 32.768 |
| str_nw_mera_open_26 | **621.213 ± 7.132** | 865.039 ± 5.198 | 656.035 ± 6.770 | 1648.774 ± 9.458 | 1119.781 ± 12.541 |
| tensornetwork_permutation_focus_step409_316 | **194.831 ± 2.940** | 328.081 ± 18.433 | 449.876 ± 3.246 | 650.005 ± 12.445 | 411.068 ± 107.001 |
| tensornetwork_permutation_light_415 | **200.399 ± 1.798** | 236.761 ± 8.074 | 416.003 ± 2.814 | 675.622 ± 16.566 | 418.159 ± 14.992 |

##### Strategy: opt_size

Median ± IQR (ms). JULIA_NUM_THREADS=1, OMP_NUM_THREADS=1, RAYON_NUM_THREADS=1.

| Instance | tenferro-rs trace mode (ms) | tenferro-rs eager mode (ms) | PyTorch Python (ms) | JAX Python (XLA CPU dot) (ms) | OMEinsum.jl OpenBLAS (ms) |
|---|---:|---:|---:|---:|---:|
| bin_batched_matmul_b32_m128_n128_k128 | 1.489 ± 0.092 | 1.513 ± 0.045 | **1.427 ± 0.059** | 3.876 ± 0.079 | 6.652 ± 3.683 |
| bin_batched_matmul_b32_m64_n64_k64 | **0.191 ± 0.020** | 0.202 ± 0.021 | 0.229 ± 0.032 | 0.746 ± 0.029 | 0.664 ± 0.207 |
| bin_batched_outer_product_compact_j16_k16_o64_t64 | 0.433 ± 0.035 | 0.440 ± 0.014 | **0.342 ± 0.028** | 0.531 ± 0.037 | 0.618 ± 2.258 |
| bin_batched_outer_product_noncompact_j16_k16_o64_t64 | 0.781 ± 0.024 | 0.445 ± 0.024 | **0.344 ± 0.023** | 0.530 ± 0.030 | 3.199 ± 2.730 |
| bin_elementwise_mul_2048x2048 | **1.394 ± 0.032** | 1.496 ± 0.050 | 11.939 ± 0.283 | 14.747 ± 0.167 | 13.024 ± 1.805 |
| bin_elementwise_mul_512x512 | 0.224 ± 0.008 | **0.203 ± 0.009** | 0.238 ± 0.018 | 0.514 ± 0.029 | 0.229 ± 0.437 |
| bin_matmul_1024 | 23.178 ± 0.204 | 23.251 ± 0.190 | **21.433 ± 0.501** | 54.840 ± 0.372 | 48.060 ± 5.680 |
| bin_matmul_256 | 0.373 ± 0.031 | **0.359 ± 0.020** | 0.384 ± 0.036 | 1.076 ± 0.035 | 0.740 ± 0.070 |
| bin_omeinsum_batched_matmul_8x8_batch_4 | 0.013 ± 0.001 | **0.005 ± 0.003** | 0.021 ± 0.005 | 0.111 ± 0.020 | 0.008 ± 0.001 |
| bin_omeinsum_high_d_12x12_contract_4_batch_4 | 0.024 ± 0.005 | **0.020 ± 0.001** | 0.072 ± 0.001 | 0.176 ± 0.029 | 0.030 ± 0.002 |
| bin_omeinsum_matmul_10x10 | 0.011 ± 0.000 | **0.005 ± 0.001** | 0.016 ± 0.000 | 0.072 ± 0.011 | 0.014 ± 0.001 |
| bin_outer_product_4096 | 44.165 ± 0.995 | 44.248 ± 0.729 | **37.944 ± 0.249** | 39.336 ± 0.906 | 273.176 ± 36.298 |
| bin_permuted_r4_abcd_dbef_acef_d32 | **24.904 ± 0.434** | 25.413 ± 0.145 | 33.057 ± 0.360 | 59.703 ± 0.568 | 43.780 ± 6.404 |
| gm_queen5_5_3.wcsp | **1465.565 ± 8.505** | 1556.306 ± 16.273 | 1765.123 ± 16.681 | 1912.305 ± 16.561 | 2387.448 ± 23.505 |
| lm_batch_likelihood_brackets_4_4d | 20.161 ± 0.377 | 22.329 ± 0.543 | 19.767 ± 0.571 | **14.939 ± 0.384** | 30.280 ± 14.833 |
| lm_batch_likelihood_sentence_3_12d | 39.550 ± 1.007 | 81.192 ± 0.682 | **29.974 ± 0.865** | 101.277 ± 2.156 | 95.543 ± 60.524 |
| lm_batch_likelihood_sentence_4_4d | 18.985 ± 0.138 | 26.899 ± 0.356 | 19.931 ± 0.316 | **16.779 ± 1.412** | 28.823 ± 13.435 |
| nary_matmul_chain_64 | 0.023 ± 0.003 | **0.018 ± 0.001** | 0.037 ± 0.009 | 0.131 ± 0.014 | 0.047 ± 0.031 |
| str_matrix_chain_multiplication_100 | 8.956 ± 0.495 | 8.633 ± 0.237 | **7.070 ± 0.177** | 14.005 ± 0.249 | 13.491 ± 0.764 |
| str_mps_varying_inner_product_200 | 12.393 ± 0.308 | 12.300 ± 0.349 | **9.160 ± 0.296** | 23.439 ± 1.320 | 17.361 ± 1.396 |
| str_nw_mera_closed_120 | 726.053 ± 10.648 | **664.881 ± 7.850** | 762.882 ± 5.972 | 1755.120 ± 33.837 | 1007.184 ± 46.542 |
| str_nw_mera_open_26 | **620.465 ± 5.320** | 900.448 ± 6.430 | 663.452 ± 2.863 | 1733.301 ± 41.851 | 1123.101 ± 12.471 |
| tensornetwork_permutation_focus_step409_316 | **194.831 ± 2.940** | 328.081 ± 18.433 | 449.876 ± 3.246 | 650.005 ± 12.445 | 411.068 ± 107.001 |
| tensornetwork_permutation_light_415 | **200.399 ± 1.798** | 236.761 ± 8.074 | 416.003 ± 2.814 | 675.622 ± 16.566 | 418.159 ± 14.992 |

## Threads: 4

Source report: `data/results/amd-cpu/cpu/einsum/20261230_182310/report.md`.


- Suite: `cpu/einsum`
- Target profile: `amd-cpu`
- Suite file: `benchmarks/cpu/einsum.yaml`
- Run metadata: `data/results/amd-cpu/cpu/einsum/20261230_182310/run.yaml`
- Timestamp: `2026-12-30T18:23:10.684608+00:00`

Latest run: `./scripts/run_all.sh 4`.

This file is generated from one suite run under `data/results/amd-cpu/cpu/einsum/20261230_182310`.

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

### Julia / OMEinsum.jl Backend

- Julia: version `1.13.6`, OMEinsum.jl `0.9.4`, BLAS provider `LBTConfig([ILP64] libopenblas64_.so)`, probe threads `4`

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

- `data/results/amd-cpu/cpu/einsum/20261230_182310/jax_cpu_t4_20261230_182310.log`
- `data/results/amd-cpu/cpu/einsum/20261230_182310/julia_omeinsum_t4_20261230_182310.log`
- `data/results/amd-cpu/cpu/einsum/20261230_182310/pytorch_cpu_t4_20261230_182310.log`
- `data/results/amd-cpu/cpu/einsum/20261230_182310/tenferro_eager_t4_20261230_182310.log`
- `data/results/amd-cpu/cpu/einsum/20261230_182310/tenferro_trace_t4_20261230_182310.log`

##### Strategy: opt_flops

Median ± IQR (ms). JULIA_NUM_THREADS=4, OMP_NUM_THREADS=4, RAYON_NUM_THREADS=4.

| Instance | tenferro-rs trace mode (ms) | tenferro-rs eager mode (ms) | PyTorch Python (ms) | JAX Python (XLA CPU dot) (ms) | OMEinsum.jl OpenBLAS (ms) |
|---|---:|---:|---:|---:|---:|
| bin_batched_matmul_b32_m128_n128_k128 | 0.980 ± 0.044 | 0.982 ± 0.022 | **0.811 ± 0.058** | 2.481 ± 0.466 | 9.380 ± 7.081 |
| bin_batched_matmul_b32_m64_n64_k64 | 0.171 ± 0.008 | 0.190 ± 0.007 | **0.124 ± 0.019** | 0.803 ± 0.148 | 0.594 ± 0.174 |
| bin_batched_outer_product_compact_j16_k16_o64_t64 | 0.215 ± 0.013 | 0.206 ± 0.010 | **0.197 ± 0.020** | 0.440 ± 0.027 | 0.666 ± 1.243 |
| bin_batched_outer_product_noncompact_j16_k16_o64_t64 | 0.261 ± 0.023 | 0.208 ± 0.050 | **0.190 ± 0.015** | 0.436 ± 0.019 | 4.685 ± 2.574 |
| bin_elementwise_mul_2048x2048 | 0.616 ± 0.025 | **0.607 ± 0.019** | 4.992 ± 0.271 | 8.307 ± 0.295 | 13.848 ± 1.198 |
| bin_elementwise_mul_512x512 | 0.124 ± 0.006 | **0.114 ± 0.005** | 0.132 ± 0.014 | 0.419 ± 0.104 | 0.243 ± 0.027 |
| bin_matmul_1024 | 13.584 ± 0.109 | 13.582 ± 0.120 | **10.893 ± 0.220** | 27.553 ± 0.596 | 37.456 ± 6.034 |
| bin_matmul_256 | 0.208 ± 0.020 | **0.195 ± 0.023** | 0.229 ± 0.023 | 0.658 ± 0.108 | 0.589 ± 0.068 |
| bin_omeinsum_batched_matmul_8x8_batch_4 | 0.010 ± 0.000 | **0.006 ± 0.000** | 0.024 ± 0.004 | 0.113 ± 0.016 | 0.008 ± 0.002 |
| bin_omeinsum_high_d_12x12_contract_4_batch_4 | 0.033 ± 0.002 | **0.027 ± 0.003** | 0.096 ± 0.023 | 0.165 ± 0.018 | 0.040 ± 0.019 |
| bin_omeinsum_matmul_10x10 | 0.017 ± 0.001 | **0.011 ± 0.005** | 0.018 ± 0.000 | 0.075 ± 0.013 | 0.016 ± 0.001 |
| bin_outer_product_4096 | 16.998 ± 0.240 | 16.855 ± 0.314 | **14.509 ± 0.477** | 22.196 ± 0.328 | 260.076 ± 28.221 |
| bin_permuted_r4_abcd_dbef_acef_d32 | 12.889 ± 0.137 | **12.874 ± 0.137** | 15.009 ± 0.291 | 31.992 ± 1.228 | 36.609 ± 11.567 |
| gm_queen5_5_3.wcsp | 2497.088 ± 28.007 | 2777.604 ± 49.474 | **1841.395 ± 30.867** | 3016.985 ± 40.501 | 6160.956 ± 102.282 |
| lm_batch_likelihood_brackets_4_4d | **10.051 ± 0.095** | 15.187 ± 0.367 | 10.672 ± 0.174 | 21.459 ± 1.567 | 32.555 ± 16.848 |
| lm_batch_likelihood_sentence_3_12d | 15.465 ± 0.147 | 51.058 ± 1.824 | **14.193 ± 0.336** | 48.150 ± 7.392 | 47.520 ± 5.562 |
| lm_batch_likelihood_sentence_4_4d | **11.075 ± 0.074** | 15.869 ± 0.437 | 11.501 ± 0.126 | 23.044 ± 1.023 | 25.121 ± 7.437 |
| nary_matmul_chain_64 | 0.032 ± 0.002 | **0.030 ± 0.001** | 0.033 ± 0.003 | 0.116 ± 0.026 | 0.050 ± 0.004 |
| str_matrix_chain_multiplication_100 | **3.616 ± 0.092** | 3.918 ± 0.066 | 4.390 ± 0.175 | 12.479 ± 0.577 | 13.665 ± 0.427 |
| str_mps_varying_inner_product_200 | 9.495 ± 0.460 | 10.454 ± 0.310 | **8.873 ± 0.200** | 25.741 ± 0.521 | 18.287 ± 2.230 |
| str_nw_mera_closed_120 | **397.516 ± 7.970** | 443.109 ± 13.214 | 545.165 ± 11.049 | 913.400 ± 10.980 | 859.644 ± 55.238 |
| str_nw_mera_open_26 | 359.766 ± 6.851 | 460.394 ± 5.358 | **347.283 ± 12.571** | 766.002 ± 16.275 | 882.022 ± 26.501 |
| tensornetwork_permutation_focus_step409_316 | **120.926 ± 1.941** | 156.827 ± 1.856 | 215.724 ± 3.443 | 351.442 ± 7.824 | 382.992 ± 23.187 |
| tensornetwork_permutation_light_415 | 140.601 ± 1.066 | **109.006 ± 1.107** | 214.142 ± 5.972 | 353.232 ± 13.021 | 382.307 ± 21.703 |

##### Strategy: opt_size

Median ± IQR (ms). JULIA_NUM_THREADS=4, OMP_NUM_THREADS=4, RAYON_NUM_THREADS=4.

| Instance | tenferro-rs trace mode (ms) | tenferro-rs eager mode (ms) | PyTorch Python (ms) | JAX Python (XLA CPU dot) (ms) | OMEinsum.jl OpenBLAS (ms) |
|---|---:|---:|---:|---:|---:|
| bin_batched_matmul_b32_m128_n128_k128 | 0.980 ± 0.044 | 0.982 ± 0.022 | **0.811 ± 0.058** | 2.481 ± 0.466 | 9.380 ± 7.081 |
| bin_batched_matmul_b32_m64_n64_k64 | 0.171 ± 0.008 | 0.190 ± 0.007 | **0.124 ± 0.019** | 0.803 ± 0.148 | 0.594 ± 0.174 |
| bin_batched_outer_product_compact_j16_k16_o64_t64 | 0.215 ± 0.013 | 0.206 ± 0.010 | **0.197 ± 0.020** | 0.440 ± 0.027 | 0.666 ± 1.243 |
| bin_batched_outer_product_noncompact_j16_k16_o64_t64 | 0.261 ± 0.023 | 0.208 ± 0.050 | **0.190 ± 0.015** | 0.436 ± 0.019 | 4.685 ± 2.574 |
| bin_elementwise_mul_2048x2048 | 0.616 ± 0.025 | **0.607 ± 0.019** | 4.992 ± 0.271 | 8.307 ± 0.295 | 13.848 ± 1.198 |
| bin_elementwise_mul_512x512 | 0.124 ± 0.006 | **0.114 ± 0.005** | 0.132 ± 0.014 | 0.419 ± 0.104 | 0.243 ± 0.027 |
| bin_matmul_1024 | 13.584 ± 0.109 | 13.582 ± 0.120 | **10.893 ± 0.220** | 27.553 ± 0.596 | 37.456 ± 6.034 |
| bin_matmul_256 | 0.208 ± 0.020 | **0.195 ± 0.023** | 0.229 ± 0.023 | 0.658 ± 0.108 | 0.589 ± 0.068 |
| bin_omeinsum_batched_matmul_8x8_batch_4 | 0.010 ± 0.000 | **0.006 ± 0.000** | 0.024 ± 0.004 | 0.113 ± 0.016 | 0.008 ± 0.002 |
| bin_omeinsum_high_d_12x12_contract_4_batch_4 | 0.033 ± 0.002 | **0.027 ± 0.003** | 0.096 ± 0.023 | 0.165 ± 0.018 | 0.040 ± 0.019 |
| bin_omeinsum_matmul_10x10 | 0.017 ± 0.001 | **0.011 ± 0.005** | 0.018 ± 0.000 | 0.075 ± 0.013 | 0.016 ± 0.001 |
| bin_outer_product_4096 | 16.998 ± 0.240 | 16.855 ± 0.314 | **14.509 ± 0.477** | 22.196 ± 0.328 | 260.076 ± 28.221 |
| bin_permuted_r4_abcd_dbef_acef_d32 | 12.889 ± 0.137 | **12.874 ± 0.137** | 15.009 ± 0.291 | 31.992 ± 1.228 | 36.609 ± 11.567 |
| gm_queen5_5_3.wcsp | **652.667 ± 10.204** | 795.805 ± 13.259 | 737.004 ± 10.187 | 1265.637 ± 16.974 | 2229.869 ± 70.464 |
| lm_batch_likelihood_brackets_4_4d | 11.182 ± 0.214 | 13.931 ± 0.241 | **10.103 ± 0.096** | 20.500 ± 1.357 | 32.548 ± 28.331 |
| lm_batch_likelihood_sentence_3_12d | 17.366 ± 0.338 | 56.537 ± 0.692 | **14.147 ± 0.277** | 52.862 ± 6.126 | 69.224 ± 38.674 |
| lm_batch_likelihood_sentence_4_4d | **10.179 ± 0.226** | 15.062 ± 0.212 | 10.253 ± 0.085 | 21.928 ± 2.175 | 31.853 ± 5.418 |
| nary_matmul_chain_64 | 0.032 ± 0.002 | **0.030 ± 0.001** | 0.033 ± 0.003 | 0.116 ± 0.026 | 0.050 ± 0.004 |
| str_matrix_chain_multiplication_100 | **4.000 ± 0.137** | 4.242 ± 0.096 | 4.286 ± 0.113 | 12.404 ± 0.802 | 14.154 ± 1.314 |
| str_mps_varying_inner_product_200 | 11.405 ± 0.587 | 12.109 ± 0.272 | **11.069 ± 0.931** | 28.466 ± 0.733 | 17.388 ± 1.382 |
| str_nw_mera_closed_120 | 433.808 ± 7.409 | **405.562 ± 9.603** | 426.069 ± 12.598 | 789.137 ± 21.874 | 647.474 ± 17.320 |
| str_nw_mera_open_26 | 363.297 ± 9.865 | 454.130 ± 3.994 | **349.723 ± 7.235** | 783.037 ± 18.392 | 858.971 ± 41.551 |
| tensornetwork_permutation_focus_step409_316 | **120.926 ± 1.941** | 156.827 ± 1.856 | 215.724 ± 3.443 | 351.442 ± 7.824 | 382.992 ± 23.187 |
| tensornetwork_permutation_light_415 | 140.601 ± 1.066 | **109.006 ± 1.107** | 214.142 ± 5.972 | 353.232 ± 13.021 | 382.307 ± 21.703 |
