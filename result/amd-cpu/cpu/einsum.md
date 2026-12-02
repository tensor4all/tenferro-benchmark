# CPU Einsum Benchmark Results

- Target profile: `amd-cpu`
- tenferro-rs commit: `d87a554ba64117525dd5c2415b373f8ebd09891c`
- Benchmark commit: `729ddec36c8e80061c0eef1d83e03ce1d6040985`

Generated from the explicit runs below; each section retains its own provenance and thread settings.

## Threads: 1

Source report: `data/results/amd-cpu/cpu/einsum/20261202_175314/report.md`.


- Suite: `cpu/einsum`
- Target profile: `amd-cpu`
- Suite file: `benchmarks/cpu/einsum.yaml`
- Run metadata: `data/results/amd-cpu/cpu/einsum/20261202_175314/run.yaml`
- Timestamp: `2026-12-02T17:53:14.977015+00:00`

Latest run: `./scripts/run_all.sh 1`.

This file is generated from one suite run under `data/results/amd-cpu/cpu/einsum/20261202_175314`.

- tenferro-rs commit: `d87a554ba64117525dd5c2415b373f8ebd09891c`

### CPU Information

- Model: `Intel(R) Xeon(R) 6973P-C`
- Vendor: `GenuineIntel`
- Logical CPUs: `4`
- Sockets: `1`
- Cores per socket: `2`
- Threads per core: `2`
- NUMA nodes: `1`
- Transparent huge pages: `madvise (always [madvise] never)`
- Transparent huge page defrag: `madvise (always defer defer+madvise [madvise] never)`
- Python platform: `Linux-7.0.0-1020-azure-x86_64-with-glibc2.39`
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

- `data/results/amd-cpu/cpu/einsum/20261202_175314/jax_cpu_t1_20261202_175314.log`
- `data/results/amd-cpu/cpu/einsum/20261202_175314/julia_omeinsum_t1_20261202_175314.log`
- `data/results/amd-cpu/cpu/einsum/20261202_175314/pytorch_cpu_t1_20261202_175314.log`
- `data/results/amd-cpu/cpu/einsum/20261202_175314/tenferro_eager_t1_20261202_175314.log`
- `data/results/amd-cpu/cpu/einsum/20261202_175314/tenferro_trace_t1_20261202_175314.log`

##### Strategy: opt_flops

Median ± IQR (ms). JULIA_NUM_THREADS=1, OMP_NUM_THREADS=1, RAYON_NUM_THREADS=1.

| Instance | tenferro-rs trace mode (ms) | tenferro-rs eager mode (ms) | PyTorch Python (ms) | JAX Python (XLA CPU dot) (ms) | OMEinsum.jl OpenBLAS (ms) |
|---|---:|---:|---:|---:|---:|
| bin_batched_matmul_b32_m128_n128_k128 | 2.070 ± 0.040 | 1.651 ± 0.026 | **1.497 ± 0.024** | 3.869 ± 0.052 | 6.693 ± 3.749 |
| bin_batched_matmul_b32_m64_n64_k64 | 0.326 ± 0.023 | **0.220 ± 0.009** | 0.292 ± 0.031 | 0.681 ± 0.017 | 0.665 ± 0.885 |
| bin_batched_outer_product_compact_j16_k16_o64_t64 | 0.900 ± 0.003 | 0.956 ± 0.035 | **0.330 ± 0.019** | 0.440 ± 0.020 | 0.720 ± 2.593 |
| bin_batched_outer_product_noncompact_j16_k16_o64_t64 | 0.718 ± 0.014 | 0.943 ± 0.008 | **0.331 ± 0.021** | 0.440 ± 0.016 | 3.269 ± 3.474 |
| bin_elementwise_mul_2048x2048 | 1.437 ± 0.020 | **1.422 ± 0.014** | 9.241 ± 0.240 | 16.054 ± 0.282 | 12.712 ± 2.113 |
| bin_elementwise_mul_512x512 | **0.216 ± 0.004** | 0.217 ± 0.014 | 0.249 ± 0.016 | 0.450 ± 0.028 | 0.296 ± 0.480 |
| bin_matmul_1024 | 29.407 ± 1.192 | 25.962 ± 0.656 | **23.763 ± 1.991** | 54.281 ± 1.897 | 51.604 ± 5.869 |
| bin_matmul_256 | 0.461 ± 0.019 | **0.400 ± 0.013** | 0.452 ± 0.026 | 1.051 ± 0.010 | 0.787 ± 0.065 |
| bin_omeinsum_batched_matmul_8x8_batch_4 | 0.007 ± 0.000 | **0.005 ± 0.000** | 0.019 ± 0.007 | 0.122 ± 0.025 | 0.010 ± 0.002 |
| bin_omeinsum_high_d_12x12_contract_4_batch_4 | **0.025 ± 0.002** | **0.025 ± 0.001** | 0.083 ± 0.004 | 0.158 ± 0.019 | 0.060 ± 0.023 |
| bin_omeinsum_matmul_10x10 | 0.015 ± 0.000 | **0.008 ± 0.000** | 0.018 ± 0.007 | 0.082 ± 0.011 | 0.016 ± 0.001 |
| bin_outer_product_4096 | 46.174 ± 1.156 | 47.464 ± 0.382 | **41.549 ± 3.737** | 43.252 ± 1.061 | 271.244 ± 48.799 |
| bin_permuted_r4_abcd_dbef_acef_d32 | 25.669 ± 1.172 | **25.348 ± 0.846** | 33.226 ± 2.105 | 59.414 ± 4.011 | 46.949 ± 5.234 |
| gm_queen5_5_3.wcsp | 5803.071 ± 38.068 | **4180.980 ± 55.159** | 4515.069 ± 76.524 | 4962.597 ± 33.962 | 7028.513 ± 85.487 |
| lm_batch_likelihood_brackets_4_4d | 16.503 ± 0.493 | 28.758 ± 3.461 | 21.137 ± 0.649 | **14.958 ± 0.310** | 30.368 ± 19.670 |
| lm_batch_likelihood_sentence_3_12d | 32.183 ± 2.025 | 72.951 ± 2.667 | **27.140 ± 0.503** | 72.735 ± 3.179 | 67.378 ± 3.547 |
| lm_batch_likelihood_sentence_4_4d | 18.406 ± 0.872 | 31.123 ± 1.961 | 24.402 ± 0.686 | **18.016 ± 0.147** | 33.599 ± 2.028 |
| nary_matmul_chain_64 | 0.033 ± 0.001 | **0.032 ± 0.014** | 0.037 ± 0.014 | 0.141 ± 0.007 | 0.049 ± 0.013 |
| str_matrix_chain_multiplication_100 | 6.569 ± 0.375 | 7.055 ± 0.139 | **6.347 ± 0.436** | 12.108 ± 0.986 | 13.647 ± 1.066 |
| str_mps_varying_inner_product_200 | 8.372 ± 0.348 | 9.143 ± 0.411 | **8.070 ± 0.134** | 17.878 ± 0.837 | 20.617 ± 3.258 |
| str_nw_mera_closed_120 | **821.134 ± 19.356** | 874.374 ± 45.983 | 1104.148 ± 27.879 | 2120.643 ± 29.672 | 1418.434 ± 46.947 |
| str_nw_mera_open_26 | **678.745 ± 14.232** | 1010.477 ± 15.265 | 738.299 ± 33.088 | 1723.030 ± 39.472 | 1240.540 ± 79.229 |
| tensornetwork_permutation_focus_step409_316 | **203.729 ± 5.949** | 345.003 ± 8.539 | 465.217 ± 19.126 | 664.051 ± 21.569 | 439.891 ± 122.130 |
| tensornetwork_permutation_light_415 | **207.802 ± 3.049** | 247.975 ± 4.442 | 430.574 ± 8.676 | 676.811 ± 18.799 | 446.434 ± 14.431 |

##### Strategy: opt_size

Median ± IQR (ms). JULIA_NUM_THREADS=1, OMP_NUM_THREADS=1, RAYON_NUM_THREADS=1.

| Instance | tenferro-rs trace mode (ms) | tenferro-rs eager mode (ms) | PyTorch Python (ms) | JAX Python (XLA CPU dot) (ms) | OMEinsum.jl OpenBLAS (ms) |
|---|---:|---:|---:|---:|---:|
| bin_batched_matmul_b32_m128_n128_k128 | 2.070 ± 0.040 | 1.651 ± 0.026 | **1.497 ± 0.024** | 3.869 ± 0.052 | 6.693 ± 3.749 |
| bin_batched_matmul_b32_m64_n64_k64 | 0.326 ± 0.023 | **0.220 ± 0.009** | 0.292 ± 0.031 | 0.681 ± 0.017 | 0.665 ± 0.885 |
| bin_batched_outer_product_compact_j16_k16_o64_t64 | 0.900 ± 0.003 | 0.956 ± 0.035 | **0.330 ± 0.019** | 0.440 ± 0.020 | 0.720 ± 2.593 |
| bin_batched_outer_product_noncompact_j16_k16_o64_t64 | 0.718 ± 0.014 | 0.943 ± 0.008 | **0.331 ± 0.021** | 0.440 ± 0.016 | 3.269 ± 3.474 |
| bin_elementwise_mul_2048x2048 | 1.437 ± 0.020 | **1.422 ± 0.014** | 9.241 ± 0.240 | 16.054 ± 0.282 | 12.712 ± 2.113 |
| bin_elementwise_mul_512x512 | **0.216 ± 0.004** | 0.217 ± 0.014 | 0.249 ± 0.016 | 0.450 ± 0.028 | 0.296 ± 0.480 |
| bin_matmul_1024 | 29.407 ± 1.192 | 25.962 ± 0.656 | **23.763 ± 1.991** | 54.281 ± 1.897 | 51.604 ± 5.869 |
| bin_matmul_256 | 0.461 ± 0.019 | **0.400 ± 0.013** | 0.452 ± 0.026 | 1.051 ± 0.010 | 0.787 ± 0.065 |
| bin_omeinsum_batched_matmul_8x8_batch_4 | 0.007 ± 0.000 | **0.005 ± 0.000** | 0.019 ± 0.007 | 0.122 ± 0.025 | 0.010 ± 0.002 |
| bin_omeinsum_high_d_12x12_contract_4_batch_4 | **0.025 ± 0.002** | **0.025 ± 0.001** | 0.083 ± 0.004 | 0.158 ± 0.019 | 0.060 ± 0.023 |
| bin_omeinsum_matmul_10x10 | 0.015 ± 0.000 | **0.008 ± 0.000** | 0.018 ± 0.007 | 0.082 ± 0.011 | 0.016 ± 0.001 |
| bin_outer_product_4096 | 46.174 ± 1.156 | 47.464 ± 0.382 | **41.549 ± 3.737** | 43.252 ± 1.061 | 271.244 ± 48.799 |
| bin_permuted_r4_abcd_dbef_acef_d32 | 25.669 ± 1.172 | **25.348 ± 0.846** | 33.226 ± 2.105 | 59.414 ± 4.011 | 46.949 ± 5.234 |
| gm_queen5_5_3.wcsp | 1682.870 ± 11.908 | **1647.939 ± 22.200** | 1882.866 ± 38.037 | 2013.481 ± 43.325 | 2509.516 ± 50.125 |
| lm_batch_likelihood_brackets_4_4d | 18.786 ± 0.903 | 31.831 ± 0.622 | 19.937 ± 0.481 | **14.962 ± 0.527** | 35.383 ± 16.064 |
| lm_batch_likelihood_sentence_3_12d | 34.818 ± 2.017 | 113.970 ± 3.186 | **30.619 ± 1.029** | 80.302 ± 6.122 | 109.124 ± 64.390 |
| lm_batch_likelihood_sentence_4_4d | 16.922 ± 0.453 | 38.296 ± 2.831 | 20.728 ± 0.581 | **16.879 ± 1.037** | 33.313 ± 46.074 |
| nary_matmul_chain_64 | 0.033 ± 0.001 | **0.032 ± 0.014** | 0.037 ± 0.014 | 0.141 ± 0.007 | 0.049 ± 0.013 |
| str_matrix_chain_multiplication_100 | **6.429 ± 0.272** | 7.650 ± 0.248 | 6.803 ± 0.196 | 12.281 ± 0.504 | 14.363 ± 1.216 |
| str_mps_varying_inner_product_200 | 8.675 ± 0.460 | 9.583 ± 0.297 | **8.613 ± 0.260** | 18.325 ± 1.034 | 19.055 ± 1.614 |
| str_nw_mera_closed_120 | 762.063 ± 33.872 | **755.263 ± 19.693** | 842.302 ± 22.340 | 1857.317 ± 52.817 | 1140.887 ± 38.917 |
| str_nw_mera_open_26 | **676.563 ± 11.725** | 1028.705 ± 12.779 | 751.250 ± 22.460 | 1761.228 ± 33.236 | 1236.315 ± 25.309 |
| tensornetwork_permutation_focus_step409_316 | **203.729 ± 5.949** | 345.003 ± 8.539 | 465.217 ± 19.126 | 664.051 ± 21.569 | 439.891 ± 122.130 |
| tensornetwork_permutation_light_415 | **207.802 ± 3.049** | 247.975 ± 4.442 | 430.574 ± 8.676 | 676.811 ± 18.799 | 446.434 ± 14.431 |

## Threads: 4

Source report: `data/results/amd-cpu/cpu/einsum/20261202_182332/report.md`.


- Suite: `cpu/einsum`
- Target profile: `amd-cpu`
- Suite file: `benchmarks/cpu/einsum.yaml`
- Run metadata: `data/results/amd-cpu/cpu/einsum/20261202_182332/run.yaml`
- Timestamp: `2026-12-02T18:23:32.129531+00:00`

Latest run: `./scripts/run_all.sh 4`.

This file is generated from one suite run under `data/results/amd-cpu/cpu/einsum/20261202_182332`.

- tenferro-rs commit: `d87a554ba64117525dd5c2415b373f8ebd09891c`

### CPU Information

- Model: `Intel(R) Xeon(R) 6973P-C`
- Vendor: `GenuineIntel`
- Logical CPUs: `4`
- Sockets: `1`
- Cores per socket: `2`
- Threads per core: `2`
- NUMA nodes: `1`
- Transparent huge pages: `madvise (always [madvise] never)`
- Transparent huge page defrag: `madvise (always defer defer+madvise [madvise] never)`
- Python platform: `Linux-7.0.0-1020-azure-x86_64-with-glibc2.39`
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

- `data/results/amd-cpu/cpu/einsum/20261202_182332/jax_cpu_t4_20261202_182332.log`
- `data/results/amd-cpu/cpu/einsum/20261202_182332/julia_omeinsum_t4_20261202_182332.log`
- `data/results/amd-cpu/cpu/einsum/20261202_182332/pytorch_cpu_t4_20261202_182332.log`
- `data/results/amd-cpu/cpu/einsum/20261202_182332/tenferro_eager_t4_20261202_182332.log`
- `data/results/amd-cpu/cpu/einsum/20261202_182332/tenferro_trace_t4_20261202_182332.log`

##### Strategy: opt_flops

Median ± IQR (ms). JULIA_NUM_THREADS=4, OMP_NUM_THREADS=4, RAYON_NUM_THREADS=4.

| Instance | tenferro-rs trace mode (ms) | tenferro-rs eager mode (ms) | PyTorch Python (ms) | JAX Python (XLA CPU dot) (ms) | OMEinsum.jl OpenBLAS (ms) |
|---|---:|---:|---:|---:|---:|
| bin_batched_matmul_b32_m128_n128_k128 | 1.718 ± 0.075 | 1.230 ± 0.040 | **0.862 ± 0.034** | 2.647 ± 0.525 | 10.134 ± 5.881 |
| bin_batched_matmul_b32_m64_n64_k64 | 0.418 ± 0.033 | 0.357 ± 0.017 | **0.138 ± 0.016** | 0.854 ± 0.019 | 0.748 ± 1.705 |
| bin_batched_outer_product_compact_j16_k16_o64_t64 | 0.343 ± 0.046 | 0.322 ± 0.017 | **0.186 ± 0.015** | 0.428 ± 0.091 | 2.703 ± 2.099 |
| bin_batched_outer_product_noncompact_j16_k16_o64_t64 | 0.300 ± 0.020 | 0.317 ± 0.017 | **0.193 ± 0.031** | 0.434 ± 0.026 | 3.746 ± 4.498 |
| bin_elementwise_mul_2048x2048 | 0.634 ± 0.019 | **0.612 ± 0.015** | 4.499 ± 0.270 | 9.179 ± 0.146 | 11.371 ± 2.205 |
| bin_elementwise_mul_512x512 | 0.125 ± 0.014 | **0.122 ± 0.029** | 0.135 ± 0.016 | 0.423 ± 0.028 | 0.263 ± 0.418 |
| bin_matmul_1024 | 17.420 ± 1.064 | 15.179 ± 1.586 | **11.507 ± 0.804** | 28.838 ± 1.500 | 40.879 ± 9.403 |
| bin_matmul_256 | 0.309 ± 0.016 | **0.233 ± 0.010** | 0.238 ± 0.013 | 0.783 ± 0.056 | 0.612 ± 0.069 |
| bin_omeinsum_batched_matmul_8x8_batch_4 | 0.010 ± 0.000 | **0.008 ± 0.000** | 0.021 ± 0.001 | 0.115 ± 0.018 | 0.009 ± 0.001 |
| bin_omeinsum_high_d_12x12_contract_4_batch_4 | **0.029 ± 0.001** | **0.029 ± 0.001** | 0.103 ± 0.009 | 0.199 ± 0.030 | 0.062 ± 0.025 |
| bin_omeinsum_matmul_10x10 | 0.018 ± 0.000 | **0.013 ± 0.000** | 0.019 ± 0.001 | 0.089 ± 0.012 | 0.021 ± 0.005 |
| bin_outer_product_4096 | 17.627 ± 0.648 | 17.838 ± 1.067 | **14.656 ± 0.793** | 23.675 ± 0.412 | 296.257 ± 38.491 |
| bin_permuted_r4_abcd_dbef_acef_d32 | **12.804 ± 0.178** | 13.576 ± 1.533 | 15.845 ± 1.064 | 30.797 ± 2.040 | 34.950 ± 8.370 |
| gm_queen5_5_3.wcsp | 2690.055 ± 21.895 | 2838.124 ± 73.240 | **1859.761 ± 24.137** | 3304.586 ± 74.597 | 6465.942 ± 113.842 |
| lm_batch_likelihood_brackets_4_4d | **9.704 ± 0.241** | 15.910 ± 1.335 | 10.080 ± 0.208 | 22.081 ± 1.204 | 29.975 ± 19.590 |
| lm_batch_likelihood_sentence_3_12d | 15.496 ± 0.221 | 55.085 ± 1.596 | **14.833 ± 0.276** | 54.247 ± 7.336 | 62.104 ± 20.815 |
| lm_batch_likelihood_sentence_4_4d | **10.666 ± 0.248** | 15.923 ± 0.441 | 11.351 ± 0.499 | 22.282 ± 0.887 | 35.957 ± 18.255 |
| nary_matmul_chain_64 | 0.045 ± 0.010 | 0.048 ± 0.003 | **0.034 ± 0.002** | 0.153 ± 0.026 | 0.064 ± 0.024 |
| str_matrix_chain_multiplication_100 | 4.882 ± 0.358 | 5.565 ± 0.109 | **4.422 ± 0.113** | 13.978 ± 0.921 | 12.799 ± 1.238 |
| str_mps_varying_inner_product_200 | 9.278 ± 0.249 | 10.402 ± 0.313 | **8.836 ± 0.175** | 26.185 ± 2.440 | 20.297 ± 2.868 |
| str_nw_mera_closed_120 | **429.950 ± 15.622** | 491.290 ± 15.184 | 593.498 ± 19.744 | 982.911 ± 13.109 | 929.979 ± 48.502 |
| str_nw_mera_open_26 | 376.193 ± 9.817 | 513.540 ± 13.765 | **356.181 ± 23.499** | 829.057 ± 30.049 | 927.806 ± 32.812 |
| tensornetwork_permutation_focus_step409_316 | **124.082 ± 3.096** | 180.894 ± 8.526 | 221.666 ± 11.292 | 356.529 ± 12.678 | 411.876 ± 29.215 |
| tensornetwork_permutation_light_415 | 149.030 ± 6.656 | **111.688 ± 4.333** | 215.637 ± 6.482 | 369.271 ± 6.029 | 405.844 ± 54.817 |

##### Strategy: opt_size

Median ± IQR (ms). JULIA_NUM_THREADS=4, OMP_NUM_THREADS=4, RAYON_NUM_THREADS=4.

| Instance | tenferro-rs trace mode (ms) | tenferro-rs eager mode (ms) | PyTorch Python (ms) | JAX Python (XLA CPU dot) (ms) | OMEinsum.jl OpenBLAS (ms) |
|---|---:|---:|---:|---:|---:|
| bin_batched_matmul_b32_m128_n128_k128 | 1.718 ± 0.075 | 1.230 ± 0.040 | **0.862 ± 0.034** | 2.647 ± 0.525 | 10.134 ± 5.881 |
| bin_batched_matmul_b32_m64_n64_k64 | 0.418 ± 0.033 | 0.357 ± 0.017 | **0.138 ± 0.016** | 0.854 ± 0.019 | 0.748 ± 1.705 |
| bin_batched_outer_product_compact_j16_k16_o64_t64 | 0.343 ± 0.046 | 0.322 ± 0.017 | **0.186 ± 0.015** | 0.428 ± 0.091 | 2.703 ± 2.099 |
| bin_batched_outer_product_noncompact_j16_k16_o64_t64 | 0.300 ± 0.020 | 0.317 ± 0.017 | **0.193 ± 0.031** | 0.434 ± 0.026 | 3.746 ± 4.498 |
| bin_elementwise_mul_2048x2048 | 0.634 ± 0.019 | **0.612 ± 0.015** | 4.499 ± 0.270 | 9.179 ± 0.146 | 11.371 ± 2.205 |
| bin_elementwise_mul_512x512 | 0.125 ± 0.014 | **0.122 ± 0.029** | 0.135 ± 0.016 | 0.423 ± 0.028 | 0.263 ± 0.418 |
| bin_matmul_1024 | 17.420 ± 1.064 | 15.179 ± 1.586 | **11.507 ± 0.804** | 28.838 ± 1.500 | 40.879 ± 9.403 |
| bin_matmul_256 | 0.309 ± 0.016 | **0.233 ± 0.010** | 0.238 ± 0.013 | 0.783 ± 0.056 | 0.612 ± 0.069 |
| bin_omeinsum_batched_matmul_8x8_batch_4 | 0.010 ± 0.000 | **0.008 ± 0.000** | 0.021 ± 0.001 | 0.115 ± 0.018 | 0.009 ± 0.001 |
| bin_omeinsum_high_d_12x12_contract_4_batch_4 | **0.029 ± 0.001** | **0.029 ± 0.001** | 0.103 ± 0.009 | 0.199 ± 0.030 | 0.062 ± 0.025 |
| bin_omeinsum_matmul_10x10 | 0.018 ± 0.000 | **0.013 ± 0.000** | 0.019 ± 0.001 | 0.089 ± 0.012 | 0.021 ± 0.005 |
| bin_outer_product_4096 | 17.627 ± 0.648 | 17.838 ± 1.067 | **14.656 ± 0.793** | 23.675 ± 0.412 | 296.257 ± 38.491 |
| bin_permuted_r4_abcd_dbef_acef_d32 | **12.804 ± 0.178** | 13.576 ± 1.533 | 15.845 ± 1.064 | 30.797 ± 2.040 | 34.950 ± 8.370 |
| gm_queen5_5_3.wcsp | **742.576 ± 18.025** | 826.095 ± 6.052 | 776.875 ± 31.204 | 1341.728 ± 29.388 | 2307.875 ± 66.411 |
| lm_batch_likelihood_brackets_4_4d | 11.387 ± 0.302 | 16.710 ± 0.601 | **10.595 ± 0.373** | 20.828 ± 1.022 | 37.510 ± 3.534 |
| lm_batch_likelihood_sentence_3_12d | 18.436 ± 0.541 | 67.480 ± 1.895 | **14.230 ± 0.412** | 49.738 ± 8.140 | 70.702 ± 49.468 |
| lm_batch_likelihood_sentence_4_4d | 11.007 ± 0.450 | 19.739 ± 1.654 | **10.159 ± 0.215** | 21.025 ± 1.636 | 35.925 ± 10.765 |
| nary_matmul_chain_64 | 0.045 ± 0.010 | 0.048 ± 0.003 | **0.034 ± 0.002** | 0.153 ± 0.026 | 0.064 ± 0.024 |
| str_matrix_chain_multiplication_100 | 4.807 ± 0.118 | 6.121 ± 0.427 | **4.349 ± 0.041** | 13.497 ± 0.947 | 12.626 ± 4.497 |
| str_mps_varying_inner_product_200 | 11.987 ± 0.289 | 13.843 ± 0.584 | **9.890 ± 0.243** | 27.787 ± 3.452 | 18.308 ± 3.418 |
| str_nw_mera_closed_120 | 467.788 ± 14.779 | **442.882 ± 21.322** | 473.575 ± 15.984 | 824.977 ± 21.238 | 706.836 ± 18.316 |
| str_nw_mera_open_26 | 410.185 ± 21.289 | 518.762 ± 11.621 | **369.709 ± 7.717** | 818.586 ± 24.595 | 907.081 ± 35.761 |
| tensornetwork_permutation_focus_step409_316 | **124.082 ± 3.096** | 180.894 ± 8.526 | 221.666 ± 11.292 | 356.529 ± 12.678 | 411.876 ± 29.215 |
| tensornetwork_permutation_light_415 | 149.030 ± 6.656 | **111.688 ± 4.333** | 215.637 ± 6.482 | 369.271 ± 6.029 | 405.844 ± 54.817 |
