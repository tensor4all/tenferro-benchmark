# CPU Einsum Benchmark Results

- Target profile: `amd-cpu`
- tenferro-rs commit: `52861eea99e507c87c6e1d780b6b3b1df8e39ab2`
- Benchmark commit: `c219e6ad406a2768040067223aa7f25ec1c83a2c`

Generated from the explicit runs below; each section retains its own provenance and thread settings.

## Threads: 1

Source report: `data/results/amd-cpu/cpu/einsum/20261219_175218/report.md`.


- Suite: `cpu/einsum`
- Target profile: `amd-cpu`
- Suite file: `benchmarks/cpu/einsum.yaml`
- Run metadata: `data/results/amd-cpu/cpu/einsum/20261219_175218/run.yaml`
- Timestamp: `2026-12-19T17:52:18.271928+00:00`

Latest run: `./scripts/run_all.sh 1`.

This file is generated from one suite run under `data/results/amd-cpu/cpu/einsum/20261219_175218`.

- tenferro-rs commit: `52861eea99e507c87c6e1d780b6b3b1df8e39ab2`

### CPU Information

- Model: `INTEL(R) XEON(R) PLATINUM 8573C`
- Vendor: `GenuineIntel`
- Logical CPUs: `4`
- Sockets: `1`
- Cores per socket: `2`
- Threads per core: `2`
- NUMA nodes: `1`
- Transparent huge pages: `madvise (always [madvise] never)`
- Transparent huge page defrag: `madvise (always defer defer+madvise [madvise] never)`
- Python platform: `Linux-7.0.0-1024-azure-x86_64-with-glibc2.39`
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

- Julia: version `1.13.5`, OMEinsum.jl `0.9.4`, BLAS provider `LBTConfig([ILP64] libopenblas64_.so)`, probe threads `1`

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

- `data/results/amd-cpu/cpu/einsum/20261219_175218/jax_cpu_t1_20261219_175218.log`
- `data/results/amd-cpu/cpu/einsum/20261219_175218/julia_omeinsum_t1_20261219_175218.log`
- `data/results/amd-cpu/cpu/einsum/20261219_175218/pytorch_cpu_t1_20261219_175218.log`
- `data/results/amd-cpu/cpu/einsum/20261219_175218/tenferro_eager_t1_20261219_175218.log`
- `data/results/amd-cpu/cpu/einsum/20261219_175218/tenferro_trace_t1_20261219_175218.log`

##### Strategy: opt_flops

Median ± IQR (ms). JULIA_NUM_THREADS=1, OMP_NUM_THREADS=1, RAYON_NUM_THREADS=1.

| Instance | tenferro-rs trace mode (ms) | tenferro-rs eager mode (ms) | PyTorch Python (ms) | JAX Python (XLA CPU dot) (ms) | OMEinsum.jl OpenBLAS (ms) |
|---|---:|---:|---:|---:|---:|
| bin_batched_matmul_b32_m128_n128_k128 | 1.394 ± 0.013 | **1.391 ± 0.015** | 1.392 ± 0.024 | 4.106 ± 0.046 | 6.323 ± 5.580 |
| bin_batched_matmul_b32_m64_n64_k64 | **0.179 ± 0.002** | 0.184 ± 0.003 | 0.216 ± 0.012 | 0.812 ± 0.028 | 0.687 ± 0.285 |
| bin_batched_outer_product_compact_j16_k16_o64_t64 | 0.647 ± 0.144 | 0.609 ± 0.139 | **0.344 ± 0.019** | 0.535 ± 0.027 | 1.202 ± 2.580 |
| bin_batched_outer_product_noncompact_j16_k16_o64_t64 | 0.801 ± 0.013 | 0.660 ± 0.035 | **0.341 ± 0.008** | 0.535 ± 0.033 | 3.712 ± 2.513 |
| bin_elementwise_mul_2048x2048 | **1.297 ± 0.016** | 1.333 ± 0.035 | 9.090 ± 0.102 | 16.822 ± 0.348 | 12.577 ± 3.419 |
| bin_elementwise_mul_512x512 | 0.212 ± 0.013 | **0.203 ± 0.004** | 0.235 ± 0.016 | 0.552 ± 0.033 | 0.257 ± 0.221 |
| bin_matmul_1024 | 20.737 ± 0.118 | 20.809 ± 0.050 | **20.215 ± 0.090** | 56.374 ± 0.143 | 38.921 ± 8.273 |
| bin_matmul_256 | 0.325 ± 0.010 | **0.319 ± 0.010** | 0.382 ± 0.015 | 1.018 ± 0.010 | 0.736 ± 0.739 |
| bin_omeinsum_batched_matmul_8x8_batch_4 | 0.007 ± 0.000 | **0.004 ± 0.000** | 0.020 ± 0.001 | 0.119 ± 0.018 | 0.010 ± 0.001 |
| bin_omeinsum_high_d_12x12_contract_4_batch_4 | 0.021 ± 0.001 | **0.019 ± 0.001** | 0.081 ± 0.002 | 0.185 ± 0.023 | 0.036 ± 0.033 |
| bin_omeinsum_matmul_10x10 | 0.008 ± 0.000 | **0.007 ± 0.000** | 0.016 ± 0.001 | 0.104 ± 0.021 | 0.017 ± 0.004 |
| bin_outer_product_4096 | 47.374 ± 2.910 | 47.064 ± 2.549 | **40.871 ± 1.048** | 45.854 ± 0.272 | 297.617 ± 44.220 |
| bin_permuted_r4_abcd_dbef_acef_d32 | 22.094 ± 0.154 | **22.049 ± 0.051** | 29.401 ± 0.088 | 59.233 ± 0.471 | 36.224 ± 5.112 |
| gm_queen5_5_3.wcsp | 6009.090 ± 15.226 | **4302.380 ± 27.288** | 4447.428 ± 48.604 | 4875.291 ± 37.184 | 7076.883 ± 54.232 |
| lm_batch_likelihood_brackets_4_4d | 17.225 ± 0.096 | 19.551 ± 0.320 | 21.542 ± 0.275 | **14.765 ± 0.146** | 31.525 ± 18.786 |
| lm_batch_likelihood_sentence_3_12d | 28.335 ± 0.164 | 90.193 ± 2.502 | **24.493 ± 0.166** | 74.022 ± 0.443 | 60.324 ± 5.618 |
| lm_batch_likelihood_sentence_4_4d | 18.983 ± 0.267 | 22.054 ± 0.371 | 23.188 ± 0.453 | **17.252 ± 0.227** | 27.985 ± 1.960 |
| nary_matmul_chain_64 | **0.021 ± 0.001** | 0.022 ± 0.000 | 0.030 ± 0.018 | 0.137 ± 0.006 | 0.045 ± 0.031 |
| str_matrix_chain_multiplication_100 | **5.519 ± 0.039** | 5.906 ± 0.104 | 5.530 ± 0.116 | 13.838 ± 1.944 | 10.854 ± 0.546 |
| str_mps_varying_inner_product_200 | 7.990 ± 0.024 | 7.926 ± 0.031 | **7.367 ± 0.096** | 18.509 ± 1.898 | 17.880 ± 1.375 |
| str_nw_mera_closed_120 | **733.713 ± 3.120** | 801.526 ± 4.908 | 1062.056 ± 5.918 | 2087.007 ± 12.064 | 1285.269 ± 27.510 |
| str_nw_mera_open_26 | **620.676 ± 4.962** | 967.580 ± 5.157 | 689.414 ± 3.140 | 1692.713 ± 24.424 | 1158.982 ± 41.025 |
| tensornetwork_permutation_focus_step409_316 | **183.227 ± 6.912** | 332.288 ± 3.499 | 487.684 ± 6.017 | 624.329 ± 11.111 | 444.200 ± 8.299 |
| tensornetwork_permutation_light_415 | **191.053 ± 5.289** | 258.642 ± 2.567 | 456.342 ± 7.852 | 653.496 ± 10.991 | 449.921 ± 5.364 |

##### Strategy: opt_size

Median ± IQR (ms). JULIA_NUM_THREADS=1, OMP_NUM_THREADS=1, RAYON_NUM_THREADS=1.

| Instance | tenferro-rs trace mode (ms) | tenferro-rs eager mode (ms) | PyTorch Python (ms) | JAX Python (XLA CPU dot) (ms) | OMEinsum.jl OpenBLAS (ms) |
|---|---:|---:|---:|---:|---:|
| bin_batched_matmul_b32_m128_n128_k128 | 1.394 ± 0.013 | **1.391 ± 0.015** | 1.392 ± 0.024 | 4.106 ± 0.046 | 6.323 ± 5.580 |
| bin_batched_matmul_b32_m64_n64_k64 | **0.179 ± 0.002** | 0.184 ± 0.003 | 0.216 ± 0.012 | 0.812 ± 0.028 | 0.687 ± 0.285 |
| bin_batched_outer_product_compact_j16_k16_o64_t64 | 0.647 ± 0.144 | 0.609 ± 0.139 | **0.344 ± 0.019** | 0.535 ± 0.027 | 1.202 ± 2.580 |
| bin_batched_outer_product_noncompact_j16_k16_o64_t64 | 0.801 ± 0.013 | 0.660 ± 0.035 | **0.341 ± 0.008** | 0.535 ± 0.033 | 3.712 ± 2.513 |
| bin_elementwise_mul_2048x2048 | **1.297 ± 0.016** | 1.333 ± 0.035 | 9.090 ± 0.102 | 16.822 ± 0.348 | 12.577 ± 3.419 |
| bin_elementwise_mul_512x512 | 0.212 ± 0.013 | **0.203 ± 0.004** | 0.235 ± 0.016 | 0.552 ± 0.033 | 0.257 ± 0.221 |
| bin_matmul_1024 | 20.737 ± 0.118 | 20.809 ± 0.050 | **20.215 ± 0.090** | 56.374 ± 0.143 | 38.921 ± 8.273 |
| bin_matmul_256 | 0.325 ± 0.010 | **0.319 ± 0.010** | 0.382 ± 0.015 | 1.018 ± 0.010 | 0.736 ± 0.739 |
| bin_omeinsum_batched_matmul_8x8_batch_4 | 0.007 ± 0.000 | **0.004 ± 0.000** | 0.020 ± 0.001 | 0.119 ± 0.018 | 0.010 ± 0.001 |
| bin_omeinsum_high_d_12x12_contract_4_batch_4 | 0.021 ± 0.001 | **0.019 ± 0.001** | 0.081 ± 0.002 | 0.185 ± 0.023 | 0.036 ± 0.033 |
| bin_omeinsum_matmul_10x10 | 0.008 ± 0.000 | **0.007 ± 0.000** | 0.016 ± 0.001 | 0.104 ± 0.021 | 0.017 ± 0.004 |
| bin_outer_product_4096 | 47.374 ± 2.910 | 47.064 ± 2.549 | **40.871 ± 1.048** | 45.854 ± 0.272 | 297.617 ± 44.220 |
| bin_permuted_r4_abcd_dbef_acef_d32 | 22.094 ± 0.154 | **22.049 ± 0.051** | 29.401 ± 0.088 | 59.233 ± 0.471 | 36.224 ± 5.112 |
| gm_queen5_5_3.wcsp | **1643.660 ± 10.879** | 1691.035 ± 18.356 | 1927.243 ± 12.578 | 1974.425 ± 25.620 | 2518.190 ± 18.192 |
| lm_batch_likelihood_brackets_4_4d | 19.183 ± 0.087 | 18.029 ± 0.409 | 20.034 ± 0.282 | **14.763 ± 0.103** | 26.827 ± 27.796 |
| lm_batch_likelihood_sentence_3_12d | 33.277 ± 0.133 | 102.937 ± 3.517 | **25.134 ± 0.113** | 93.945 ± 3.752 | 81.024 ± 53.353 |
| lm_batch_likelihood_sentence_4_4d | 18.664 ± 0.061 | 21.623 ± 0.749 | 20.798 ± 0.343 | **16.390 ± 0.097** | 29.502 ± 41.055 |
| nary_matmul_chain_64 | **0.021 ± 0.001** | 0.022 ± 0.000 | 0.030 ± 0.018 | 0.137 ± 0.006 | 0.045 ± 0.031 |
| str_matrix_chain_multiplication_100 | 5.562 ± 0.014 | 6.429 ± 0.035 | **5.482 ± 0.035** | 11.763 ± 0.457 | 10.990 ± 0.288 |
| str_mps_varying_inner_product_200 | 8.964 ± 0.142 | 8.795 ± 0.068 | **7.494 ± 0.110** | 17.288 ± 0.083 | 14.736 ± 4.944 |
| str_nw_mera_closed_120 | 692.640 ± 1.803 | **665.652 ± 1.895** | 799.006 ± 2.400 | 1766.137 ± 13.107 | 987.160 ± 21.110 |
| str_nw_mera_open_26 | **632.210 ± 2.340** | 964.923 ± 2.150 | 701.772 ± 6.215 | 1713.511 ± 15.899 | 1127.831 ± 56.436 |
| tensornetwork_permutation_focus_step409_316 | **183.227 ± 6.912** | 332.288 ± 3.499 | 487.684 ± 6.017 | 624.329 ± 11.111 | 444.200 ± 8.299 |
| tensornetwork_permutation_light_415 | **191.053 ± 5.289** | 258.642 ± 2.567 | 456.342 ± 7.852 | 653.496 ± 10.991 | 449.921 ± 5.364 |

## Threads: 4

Source report: `data/results/amd-cpu/cpu/einsum/20261219_182337/report.md`.


- Suite: `cpu/einsum`
- Target profile: `amd-cpu`
- Suite file: `benchmarks/cpu/einsum.yaml`
- Run metadata: `data/results/amd-cpu/cpu/einsum/20261219_182337/run.yaml`
- Timestamp: `2026-12-19T18:23:37.324518+00:00`

Latest run: `./scripts/run_all.sh 4`.

This file is generated from one suite run under `data/results/amd-cpu/cpu/einsum/20261219_182337`.

- tenferro-rs commit: `52861eea99e507c87c6e1d780b6b3b1df8e39ab2`

### CPU Information

- Model: `INTEL(R) XEON(R) PLATINUM 8573C`
- Vendor: `GenuineIntel`
- Logical CPUs: `4`
- Sockets: `1`
- Cores per socket: `2`
- Threads per core: `2`
- NUMA nodes: `1`
- Transparent huge pages: `madvise (always [madvise] never)`
- Transparent huge page defrag: `madvise (always defer defer+madvise [madvise] never)`
- Python platform: `Linux-7.0.0-1024-azure-x86_64-with-glibc2.39`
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

- Julia: version `1.13.5`, OMEinsum.jl `0.9.4`, BLAS provider `LBTConfig([ILP64] libopenblas64_.so)`, probe threads `4`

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

- `data/results/amd-cpu/cpu/einsum/20261219_182337/jax_cpu_t4_20261219_182337.log`
- `data/results/amd-cpu/cpu/einsum/20261219_182337/julia_omeinsum_t4_20261219_182337.log`
- `data/results/amd-cpu/cpu/einsum/20261219_182337/pytorch_cpu_t4_20261219_182337.log`
- `data/results/amd-cpu/cpu/einsum/20261219_182337/tenferro_eager_t4_20261219_182337.log`
- `data/results/amd-cpu/cpu/einsum/20261219_182337/tenferro_trace_t4_20261219_182337.log`

##### Strategy: opt_flops

Median ± IQR (ms). JULIA_NUM_THREADS=4, OMP_NUM_THREADS=4, RAYON_NUM_THREADS=4.

| Instance | tenferro-rs trace mode (ms) | tenferro-rs eager mode (ms) | PyTorch Python (ms) | JAX Python (XLA CPU dot) (ms) | OMEinsum.jl OpenBLAS (ms) |
|---|---:|---:|---:|---:|---:|
| bin_batched_matmul_b32_m128_n128_k128 | 1.000 ± 0.010 | 0.787 ± 0.009 | **0.739 ± 0.595** | 2.673 ± 0.561 | 10.091 ± 5.453 |
| bin_batched_matmul_b32_m64_n64_k64 | 0.140 ± 0.014 | 0.144 ± 0.003 | **0.116 ± 0.011** | 0.709 ± 0.025 | 0.653 ± 0.755 |
| bin_batched_outer_product_compact_j16_k16_o64_t64 | 0.255 ± 0.191 | 0.249 ± 0.009 | **0.186 ± 0.012** | 0.449 ± 0.020 | 2.595 ± 1.546 |
| bin_batched_outer_product_noncompact_j16_k16_o64_t64 | 0.313 ± 0.182 | 0.249 ± 0.008 | **0.193 ± 0.024** | 0.445 ± 0.020 | 4.959 ± 3.973 |
| bin_elementwise_mul_2048x2048 | 0.796 ± 0.207 | **0.583 ± 0.011** | 4.542 ± 0.111 | 9.286 ± 0.094 | 11.167 ± 3.394 |
| bin_elementwise_mul_512x512 | 0.117 ± 0.005 | **0.108 ± 0.008** | 0.142 ± 0.164 | 0.417 ± 0.037 | 0.345 ± 0.028 |
| bin_matmul_1024 | 14.014 ± 0.129 | 13.110 ± 0.080 | **10.356 ± 0.047** | 28.460 ± 0.476 | 30.871 ± 11.644 |
| bin_matmul_256 | 0.181 ± 0.014 | **0.167 ± 0.002** | 0.206 ± 0.010 | 0.733 ± 0.076 | 0.589 ± 0.025 |
| bin_omeinsum_batched_matmul_8x8_batch_4 | 0.010 ± 0.000 | **0.006 ± 0.000** | 0.026 ± 0.001 | 0.124 ± 0.011 | 0.010 ± 0.001 |
| bin_omeinsum_high_d_12x12_contract_4_batch_4 | 0.031 ± 0.004 | **0.026 ± 0.001** | 0.116 ± 0.005 | 0.192 ± 0.027 | 0.045 ± 0.028 |
| bin_omeinsum_matmul_10x10 | 0.014 ± 0.000 | **0.012 ± 0.001** | 0.023 ± 0.004 | 0.085 ± 0.009 | 0.016 ± 0.001 |
| bin_outer_product_4096 | 17.877 ± 0.404 | 18.280 ± 0.452 | **15.320 ± 0.548** | 25.231 ± 0.356 | 286.455 ± 39.634 |
| bin_permuted_r4_abcd_dbef_acef_d32 | 12.020 ± 0.019 | **11.628 ± 0.031** | 13.529 ± 0.071 | 31.811 ± 3.280 | 28.893 ± 8.674 |
| gm_queen5_5_3.wcsp | 2857.997 ± 16.581 | 3090.247 ± 26.909 | **1875.120 ± 26.060** | 3155.994 ± 39.898 | 6574.606 ± 86.292 |
| lm_batch_likelihood_brackets_4_4d | **9.832 ± 0.155** | 13.368 ± 0.270 | 10.139 ± 0.077 | 20.376 ± 0.861 | 33.921 ± 28.354 |
| lm_batch_likelihood_sentence_3_12d | 14.733 ± 0.077 | 64.541 ± 0.772 | **13.186 ± 0.559** | 43.517 ± 9.674 | 59.749 ± 10.050 |
| lm_batch_likelihood_sentence_4_4d | 11.020 ± 0.060 | 14.454 ± 0.323 | **10.772 ± 0.137** | 21.853 ± 1.515 | 33.176 ± 8.563 |
| nary_matmul_chain_64 | 0.034 ± 0.003 | **0.028 ± 0.007** | 0.037 ± 0.003 | 0.137 ± 0.004 | 0.057 ± 0.009 |
| str_matrix_chain_multiplication_100 | **3.367 ± 0.029** | 3.799 ± 0.049 | 4.080 ± 0.046 | 12.427 ± 1.162 | 11.705 ± 1.946 |
| str_mps_varying_inner_product_200 | 8.828 ± 0.631 | 8.931 ± 0.776 | **8.639 ± 0.040** | 24.150 ± 1.124 | 18.154 ± 1.757 |
| str_nw_mera_closed_120 | **410.099 ± 5.860** | 464.556 ± 7.003 | 559.731 ± 6.740 | 944.133 ± 21.576 | 878.720 ± 57.741 |
| str_nw_mera_open_26 | 374.454 ± 3.171 | 486.689 ± 6.194 | **342.147 ± 8.608** | 777.382 ± 9.282 | 883.924 ± 55.648 |
| tensornetwork_permutation_focus_step409_316 | **118.921 ± 1.267** | 175.872 ± 2.164 | 212.640 ± 2.970 | 344.889 ± 8.377 | 434.615 ± 34.311 |
| tensornetwork_permutation_light_415 | 140.915 ± 0.901 | **112.573 ± 0.934** | 217.118 ± 3.828 | 351.517 ± 8.191 | 421.838 ± 20.761 |

##### Strategy: opt_size

Median ± IQR (ms). JULIA_NUM_THREADS=4, OMP_NUM_THREADS=4, RAYON_NUM_THREADS=4.

| Instance | tenferro-rs trace mode (ms) | tenferro-rs eager mode (ms) | PyTorch Python (ms) | JAX Python (XLA CPU dot) (ms) | OMEinsum.jl OpenBLAS (ms) |
|---|---:|---:|---:|---:|---:|
| bin_batched_matmul_b32_m128_n128_k128 | 1.000 ± 0.010 | 0.787 ± 0.009 | **0.739 ± 0.595** | 2.673 ± 0.561 | 10.091 ± 5.453 |
| bin_batched_matmul_b32_m64_n64_k64 | 0.140 ± 0.014 | 0.144 ± 0.003 | **0.116 ± 0.011** | 0.709 ± 0.025 | 0.653 ± 0.755 |
| bin_batched_outer_product_compact_j16_k16_o64_t64 | 0.255 ± 0.191 | 0.249 ± 0.009 | **0.186 ± 0.012** | 0.449 ± 0.020 | 2.595 ± 1.546 |
| bin_batched_outer_product_noncompact_j16_k16_o64_t64 | 0.313 ± 0.182 | 0.249 ± 0.008 | **0.193 ± 0.024** | 0.445 ± 0.020 | 4.959 ± 3.973 |
| bin_elementwise_mul_2048x2048 | 0.796 ± 0.207 | **0.583 ± 0.011** | 4.542 ± 0.111 | 9.286 ± 0.094 | 11.167 ± 3.394 |
| bin_elementwise_mul_512x512 | 0.117 ± 0.005 | **0.108 ± 0.008** | 0.142 ± 0.164 | 0.417 ± 0.037 | 0.345 ± 0.028 |
| bin_matmul_1024 | 14.014 ± 0.129 | 13.110 ± 0.080 | **10.356 ± 0.047** | 28.460 ± 0.476 | 30.871 ± 11.644 |
| bin_matmul_256 | 0.181 ± 0.014 | **0.167 ± 0.002** | 0.206 ± 0.010 | 0.733 ± 0.076 | 0.589 ± 0.025 |
| bin_omeinsum_batched_matmul_8x8_batch_4 | 0.010 ± 0.000 | **0.006 ± 0.000** | 0.026 ± 0.001 | 0.124 ± 0.011 | 0.010 ± 0.001 |
| bin_omeinsum_high_d_12x12_contract_4_batch_4 | 0.031 ± 0.004 | **0.026 ± 0.001** | 0.116 ± 0.005 | 0.192 ± 0.027 | 0.045 ± 0.028 |
| bin_omeinsum_matmul_10x10 | 0.014 ± 0.000 | **0.012 ± 0.001** | 0.023 ± 0.004 | 0.085 ± 0.009 | 0.016 ± 0.001 |
| bin_outer_product_4096 | 17.877 ± 0.404 | 18.280 ± 0.452 | **15.320 ± 0.548** | 25.231 ± 0.356 | 286.455 ± 39.634 |
| bin_permuted_r4_abcd_dbef_acef_d32 | 12.020 ± 0.019 | **11.628 ± 0.031** | 13.529 ± 0.071 | 31.811 ± 3.280 | 28.893 ± 8.674 |
| gm_queen5_5_3.wcsp | **738.596 ± 14.203** | 808.081 ± 13.014 | 788.846 ± 13.004 | 1292.380 ± 32.051 | 2382.954 ± 32.469 |
| lm_batch_likelihood_brackets_4_4d | 10.993 ± 0.135 | 12.804 ± 0.192 | **10.597 ± 0.139** | 21.452 ± 1.380 | 32.960 ± 29.406 |
| lm_batch_likelihood_sentence_3_12d | **16.528 ± 0.285** | 65.409 ± 0.987 | 37.007 ± 0.704 | 44.976 ± 15.663 | 68.128 ± 49.741 |
| lm_batch_likelihood_sentence_4_4d | **9.629 ± 0.067** | 13.662 ± 0.405 | 10.351 ± 0.081 | 21.307 ± 1.379 | 32.422 ± 14.536 |
| nary_matmul_chain_64 | 0.034 ± 0.003 | **0.028 ± 0.007** | 0.037 ± 0.003 | 0.137 ± 0.004 | 0.057 ± 0.009 |
| str_matrix_chain_multiplication_100 | **3.720 ± 0.072** | 4.008 ± 0.057 | 4.061 ± 0.043 | 12.346 ± 0.564 | 10.044 ± 0.611 |
| str_mps_varying_inner_product_200 | 11.959 ± 0.148 | 12.302 ± 0.200 | **10.110 ± 0.054** | 24.534 ± 1.682 | 15.027 ± 4.411 |
| str_nw_mera_closed_120 | 436.968 ± 3.890 | **414.020 ± 9.548** | 428.796 ± 7.929 | 809.964 ± 12.357 | 678.972 ± 141.033 |
| str_nw_mera_open_26 | 378.249 ± 3.585 | 487.557 ± 4.395 | **347.383 ± 9.540** | 789.959 ± 10.637 | 889.916 ± 25.858 |
| tensornetwork_permutation_focus_step409_316 | **118.921 ± 1.267** | 175.872 ± 2.164 | 212.640 ± 2.970 | 344.889 ± 8.377 | 434.615 ± 34.311 |
| tensornetwork_permutation_light_415 | 140.915 ± 0.901 | **112.573 ± 0.934** | 217.118 ± 3.828 | 351.517 ± 8.191 | 421.838 ± 20.761 |
