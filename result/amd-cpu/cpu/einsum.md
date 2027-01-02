# CPU Einsum Benchmark Results

- Target profile: `amd-cpu`
- tenferro-rs commit: `99666418ed3522d8b4369101ccf3826fdb006a39`
- Benchmark commit: `5801b6a7516d4afaa3a56efd90d3704561a2b885`

Generated from the explicit runs below; each section retains its own provenance and thread settings.

## Threads: 1

Source report: `data/results/amd-cpu/cpu/einsum/20270102_175231/report.md`.


- Suite: `cpu/einsum`
- Target profile: `amd-cpu`
- Suite file: `benchmarks/cpu/einsum.yaml`
- Run metadata: `data/results/amd-cpu/cpu/einsum/20270102_175231/run.yaml`
- Timestamp: `2027-01-02T17:52:31.209319+00:00`

Latest run: `./scripts/run_all.sh 1`.

This file is generated from one suite run under `data/results/amd-cpu/cpu/einsum/20270102_175231`.

- tenferro-rs commit: `99666418ed3522d8b4369101ccf3826fdb006a39`

### CPU Information

- Model: `AMD EPYC 7763 64-Core Processor`
- Vendor: `AuthenticAMD`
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

- `data/results/amd-cpu/cpu/einsum/20270102_175231/jax_cpu_t1_20270102_175231.log`
- `data/results/amd-cpu/cpu/einsum/20270102_175231/julia_omeinsum_t1_20270102_175231.log`
- `data/results/amd-cpu/cpu/einsum/20270102_175231/pytorch_cpu_t1_20270102_175231.log`
- `data/results/amd-cpu/cpu/einsum/20270102_175231/tenferro_eager_t1_20270102_175231.log`
- `data/results/amd-cpu/cpu/einsum/20270102_175231/tenferro_trace_t1_20270102_175231.log`

##### Strategy: opt_flops

Median ± IQR (ms). JULIA_NUM_THREADS=1, OMP_NUM_THREADS=1, RAYON_NUM_THREADS=1.

| Instance | tenferro-rs trace mode (ms) | tenferro-rs eager mode (ms) | PyTorch Python (ms) | JAX Python (XLA CPU dot) (ms) | OMEinsum.jl OpenBLAS (ms) |
|---|---:|---:|---:|---:|---:|
| bin_batched_matmul_b32_m128_n128_k128 | 2.920 ± 0.046 | **2.916 ± 0.039** | 4.395 ± 0.135 | 4.467 ± 0.030 | 7.992 ± 5.168 |
| bin_batched_matmul_b32_m64_n64_k64 | 0.410 ± 0.011 | **0.407 ± 0.008** | 0.663 ± 0.022 | 0.850 ± 0.021 | 0.946 ± 1.619 |
| bin_batched_outer_product_compact_j16_k16_o64_t64 | 0.745 ± 0.018 | 0.741 ± 0.011 | **0.228 ± 0.023** | 0.605 ± 0.034 | 3.868 ± 2.071 |
| bin_batched_outer_product_noncompact_j16_k16_o64_t64 | 0.993 ± 0.011 | 0.747 ± 0.021 | **0.196 ± 0.021** | 0.603 ± 0.023 | 4.310 ± 6.338 |
| bin_elementwise_mul_2048x2048 | 1.993 ± 0.253 | **1.987 ± 0.148** | 16.366 ± 0.410 | 18.222 ± 0.096 | 19.144 ± 4.301 |
| bin_elementwise_mul_512x512 | 0.144 ± 0.011 | **0.136 ± 0.015** | 0.157 ± 0.007 | 0.403 ± 0.021 | 0.173 ± 0.775 |
| bin_matmul_1024 | 48.605 ± 0.231 | **48.097 ± 0.261** | 60.616 ± 0.273 | 63.068 ± 2.460 | 69.183 ± 7.372 |
| bin_matmul_256 | **0.759 ± 0.009** | **0.759 ± 0.006** | 1.341 ± 0.010 | 1.168 ± 0.030 | 2.131 ± 0.169 |
| bin_omeinsum_batched_matmul_8x8_batch_4 | 0.012 ± 0.000 | **0.005 ± 0.000** | 0.035 ± 0.002 | 0.201 ± 0.014 | 0.013 ± 0.001 |
| bin_omeinsum_high_d_12x12_contract_4_batch_4 | 0.038 ± 0.010 | **0.028 ± 0.010** | 0.146 ± 0.007 | 0.265 ± 0.037 | 0.051 ± 0.001 |
| bin_omeinsum_matmul_10x10 | 0.015 ± 0.001 | **0.006 ± 0.000** | 0.035 ± 0.003 | 0.183 ± 0.033 | 0.027 ± 0.001 |
| bin_outer_product_4096 | 64.822 ± 0.341 | 64.710 ± 0.594 | **54.882 ± 0.276** | 56.957 ± 1.365 | 303.020 ± 39.816 |
| bin_permuted_r4_abcd_dbef_acef_d32 | **49.455 ± 0.786** | 49.652 ± 0.277 | 61.356 ± 0.185 | 66.124 ± 3.170 | 65.933 ± 10.109 |
| gm_queen5_5_3.wcsp | 6266.479 ± 34.167 | **5754.917 ± 69.852** | 6288.775 ± 47.557 | 8243.191 ± 78.407 | 9204.221 ± 155.344 |
| lm_batch_likelihood_brackets_4_4d | 26.452 ± 0.312 | 32.435 ± 0.654 | 35.939 ± 0.543 | **16.096 ± 0.445** | 39.340 ± 26.152 |
| lm_batch_likelihood_sentence_3_12d | **55.594 ± 0.804** | 80.891 ± 6.204 | 109.368 ± 1.609 | 99.137 ± 3.010 | 79.342 ± 5.085 |
| lm_batch_likelihood_sentence_4_4d | 29.242 ± 0.220 | 34.961 ± 0.497 | 38.369 ± 0.918 | **17.836 ± 0.528** | 46.873 ± 21.814 |
| nary_matmul_chain_64 | 0.042 ± 0.001 | **0.032 ± 0.000** | 0.078 ± 0.015 | 0.195 ± 0.016 | 0.127 ± 0.040 |
| str_matrix_chain_multiplication_100 | **11.607 ± 0.222** | 11.744 ± 0.196 | 15.615 ± 0.149 | 15.198 ± 0.349 | 16.850 ± 0.151 |
| str_mps_varying_inner_product_200 | 15.083 ± 0.314 | **14.814 ± 0.168** | 25.971 ± 0.320 | 23.992 ± 0.641 | 25.642 ± 1.478 |
| str_nw_mera_closed_120 | **1343.219 ± 5.059** | 1415.226 ± 10.778 | 2011.190 ± 8.218 | 2516.265 ± 12.431 | 1876.479 ± 53.818 |
| str_nw_mera_open_26 | **1079.298 ± 5.869** | 1485.955 ± 10.719 | 1235.090 ± 3.290 | 1987.909 ± 7.637 | 1650.040 ± 30.345 |
| tensornetwork_permutation_focus_step409_316 | **296.122 ± 2.855** | 455.775 ± 29.987 | 871.566 ± 7.115 | 731.898 ± 19.284 | 629.828 ± 55.462 |
| tensornetwork_permutation_light_415 | **291.780 ± 1.253** | 373.196 ± 13.601 | 840.637 ± 2.950 | 754.232 ± 15.695 | 625.052 ± 70.904 |

##### Strategy: opt_size

Median ± IQR (ms). JULIA_NUM_THREADS=1, OMP_NUM_THREADS=1, RAYON_NUM_THREADS=1.

| Instance | tenferro-rs trace mode (ms) | tenferro-rs eager mode (ms) | PyTorch Python (ms) | JAX Python (XLA CPU dot) (ms) | OMEinsum.jl OpenBLAS (ms) |
|---|---:|---:|---:|---:|---:|
| bin_batched_matmul_b32_m128_n128_k128 | 2.920 ± 0.046 | **2.916 ± 0.039** | 4.395 ± 0.135 | 4.467 ± 0.030 | 7.992 ± 5.168 |
| bin_batched_matmul_b32_m64_n64_k64 | 0.410 ± 0.011 | **0.407 ± 0.008** | 0.663 ± 0.022 | 0.850 ± 0.021 | 0.946 ± 1.619 |
| bin_batched_outer_product_compact_j16_k16_o64_t64 | 0.745 ± 0.018 | 0.741 ± 0.011 | **0.228 ± 0.023** | 0.605 ± 0.034 | 3.868 ± 2.071 |
| bin_batched_outer_product_noncompact_j16_k16_o64_t64 | 0.993 ± 0.011 | 0.747 ± 0.021 | **0.196 ± 0.021** | 0.603 ± 0.023 | 4.310 ± 6.338 |
| bin_elementwise_mul_2048x2048 | 1.993 ± 0.253 | **1.987 ± 0.148** | 16.366 ± 0.410 | 18.222 ± 0.096 | 19.144 ± 4.301 |
| bin_elementwise_mul_512x512 | 0.144 ± 0.011 | **0.136 ± 0.015** | 0.157 ± 0.007 | 0.403 ± 0.021 | 0.173 ± 0.775 |
| bin_matmul_1024 | 48.605 ± 0.231 | **48.097 ± 0.261** | 60.616 ± 0.273 | 63.068 ± 2.460 | 69.183 ± 7.372 |
| bin_matmul_256 | **0.759 ± 0.009** | **0.759 ± 0.006** | 1.341 ± 0.010 | 1.168 ± 0.030 | 2.131 ± 0.169 |
| bin_omeinsum_batched_matmul_8x8_batch_4 | 0.012 ± 0.000 | **0.005 ± 0.000** | 0.035 ± 0.002 | 0.201 ± 0.014 | 0.013 ± 0.001 |
| bin_omeinsum_high_d_12x12_contract_4_batch_4 | 0.038 ± 0.010 | **0.028 ± 0.010** | 0.146 ± 0.007 | 0.265 ± 0.037 | 0.051 ± 0.001 |
| bin_omeinsum_matmul_10x10 | 0.015 ± 0.001 | **0.006 ± 0.000** | 0.035 ± 0.003 | 0.183 ± 0.033 | 0.027 ± 0.001 |
| bin_outer_product_4096 | 64.822 ± 0.341 | 64.710 ± 0.594 | **54.882 ± 0.276** | 56.957 ± 1.365 | 303.020 ± 39.816 |
| bin_permuted_r4_abcd_dbef_acef_d32 | **49.455 ± 0.786** | 49.652 ± 0.277 | 61.356 ± 0.185 | 66.124 ± 3.170 | 65.933 ± 10.109 |
| gm_queen5_5_3.wcsp | **2220.642 ± 9.488** | 2271.779 ± 23.857 | 2386.527 ± 32.148 | 2863.115 ± 28.845 | 3311.535 ± 55.493 |
| lm_batch_likelihood_brackets_4_4d | 28.762 ± 0.442 | 31.638 ± 0.352 | 36.796 ± 0.483 | **15.754 ± 0.630** | 35.430 ± 43.302 |
| lm_batch_likelihood_sentence_3_12d | **57.243 ± 0.620** | 91.669 ± 1.796 | 70.081 ± 3.586 | 129.462 ± 2.834 | 115.608 ± 52.338 |
| lm_batch_likelihood_sentence_4_4d | 27.636 ± 0.495 | 35.565 ± 0.368 | 40.218 ± 0.458 | **17.457 ± 0.406** | 35.997 ± 43.518 |
| nary_matmul_chain_64 | 0.042 ± 0.001 | **0.032 ± 0.000** | 0.078 ± 0.015 | 0.195 ± 0.016 | 0.127 ± 0.040 |
| str_matrix_chain_multiplication_100 | **13.394 ± 0.161** | 13.630 ± 0.247 | 15.629 ± 0.192 | 15.424 ± 4.219 | 16.777 ± 0.398 |
| str_mps_varying_inner_product_200 | 15.635 ± 0.183 | **15.464 ± 0.080** | 25.667 ± 0.305 | 24.308 ± 0.341 | 25.208 ± 7.854 |
| str_nw_mera_closed_120 | 1331.039 ± 4.411 | **1291.258 ± 8.222** | 1581.661 ± 5.817 | 2046.798 ± 16.349 | 1547.474 ± 51.529 |
| str_nw_mera_open_26 | **1084.683 ± 3.796** | 1488.131 ± 10.688 | 1248.403 ± 1.919 | 2025.168 ± 27.792 | 1634.281 ± 26.528 |
| tensornetwork_permutation_focus_step409_316 | **296.122 ± 2.855** | 455.775 ± 29.987 | 871.566 ± 7.115 | 731.898 ± 19.284 | 629.828 ± 55.462 |
| tensornetwork_permutation_light_415 | **291.780 ± 1.253** | 373.196 ± 13.601 | 840.637 ± 2.950 | 754.232 ± 15.695 | 625.052 ± 70.904 |

## Threads: 4

Source report: `data/results/amd-cpu/cpu/einsum/20270102_183636/report.md`.


- Suite: `cpu/einsum`
- Target profile: `amd-cpu`
- Suite file: `benchmarks/cpu/einsum.yaml`
- Run metadata: `data/results/amd-cpu/cpu/einsum/20270102_183636/run.yaml`
- Timestamp: `2027-01-02T18:36:36.410434+00:00`

Latest run: `./scripts/run_all.sh 4`.

This file is generated from one suite run under `data/results/amd-cpu/cpu/einsum/20270102_183636`.

- tenferro-rs commit: `99666418ed3522d8b4369101ccf3826fdb006a39`

### CPU Information

- Model: `AMD EPYC 7763 64-Core Processor`
- Vendor: `AuthenticAMD`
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

- `data/results/amd-cpu/cpu/einsum/20270102_183636/jax_cpu_t4_20270102_183636.log`
- `data/results/amd-cpu/cpu/einsum/20270102_183636/julia_omeinsum_t4_20270102_183636.log`
- `data/results/amd-cpu/cpu/einsum/20270102_183636/pytorch_cpu_t4_20270102_183636.log`
- `data/results/amd-cpu/cpu/einsum/20270102_183636/tenferro_eager_t4_20270102_183636.log`
- `data/results/amd-cpu/cpu/einsum/20270102_183636/tenferro_trace_t4_20270102_183636.log`

##### Strategy: opt_flops

Median ± IQR (ms). JULIA_NUM_THREADS=4, OMP_NUM_THREADS=4, RAYON_NUM_THREADS=4.

| Instance | tenferro-rs trace mode (ms) | tenferro-rs eager mode (ms) | PyTorch Python (ms) | JAX Python (XLA CPU dot) (ms) | OMEinsum.jl OpenBLAS (ms) |
|---|---:|---:|---:|---:|---:|
| bin_batched_matmul_b32_m128_n128_k128 | 1.592 ± 0.026 | **1.572 ± 0.039** | 2.352 ± 0.097 | 2.967 ± 0.647 | 8.105 ± 5.317 |
| bin_batched_matmul_b32_m64_n64_k64 | 0.481 ± 0.018 | 0.458 ± 0.014 | **0.382 ± 0.014** | 0.802 ± 0.031 | 0.926 ± 0.090 |
| bin_batched_outer_product_compact_j16_k16_o64_t64 | 0.325 ± 0.017 | 0.329 ± 0.020 | **0.196 ± 0.037** | 0.478 ± 0.032 | 2.201 ± 3.409 |
| bin_batched_outer_product_noncompact_j16_k16_o64_t64 | 0.303 ± 0.014 | 0.321 ± 0.015 | **0.179 ± 0.045** | 0.461 ± 0.041 | 4.777 ± 4.532 |
| bin_elementwise_mul_2048x2048 | 0.886 ± 0.021 | **0.874 ± 0.019** | 5.947 ± 0.105 | 9.637 ± 0.208 | 16.977 ± 12.990 |
| bin_elementwise_mul_512x512 | 0.143 ± 0.032 | **0.137 ± 0.018** | 0.158 ± 0.052 | 0.408 ± 0.038 | 0.165 ± 0.040 |
| bin_matmul_1024 | 22.847 ± 0.147 | **22.788 ± 0.113** | 36.093 ± 0.431 | 36.259 ± 0.577 | 45.356 ± 11.831 |
| bin_matmul_256 | **0.395 ± 0.013** | 0.396 ± 0.012 | 0.866 ± 0.013 | 0.839 ± 0.049 | 0.962 ± 0.036 |
| bin_omeinsum_batched_matmul_8x8_batch_4 | 0.019 ± 0.004 | **0.008 ± 0.000** | 0.052 ± 0.004 | 0.193 ± 0.016 | 0.013 ± 0.002 |
| bin_omeinsum_high_d_12x12_contract_4_batch_4 | 0.054 ± 0.004 | **0.039 ± 0.003** | 0.224 ± 0.015 | 0.246 ± 0.030 | 0.084 ± 0.029 |
| bin_omeinsum_matmul_10x10 | 0.023 ± 0.004 | **0.010 ± 0.000** | 0.048 ± 0.004 | 0.145 ± 0.013 | 0.027 ± 0.002 |
| bin_outer_product_4096 | 22.447 ± 0.388 | 22.404 ± 0.403 | **18.993 ± 0.256** | 30.148 ± 0.248 | 295.311 ± 31.501 |
| bin_permuted_r4_abcd_dbef_acef_d32 | 24.937 ± 0.309 | **24.906 ± 0.182** | 30.159 ± 0.261 | 38.032 ± 1.320 | 44.458 ± 19.073 |
| gm_queen5_5_3.wcsp | 3220.556 ± 34.338 | 4082.863 ± 75.822 | **2681.948 ± 36.396** | 5395.588 ± 53.936 | 8629.097 ± 105.675 |
| lm_batch_likelihood_brackets_4_4d | 18.002 ± 0.258 | 23.064 ± 0.203 | **17.207 ± 0.615** | 23.337 ± 2.212 | 44.748 ± 26.151 |
| lm_batch_likelihood_sentence_3_12d | **28.727 ± 0.417** | 48.225 ± 2.562 | 34.534 ± 0.465 | 52.203 ± 4.807 | 82.945 ± 69.830 |
| lm_batch_likelihood_sentence_4_4d | 19.713 ± 0.289 | 24.021 ± 0.272 | **18.008 ± 0.264** | 23.970 ± 1.150 | 73.968 ± 41.265 |
| nary_matmul_chain_64 | 0.070 ± 0.010 | **0.063 ± 0.001** | 0.090 ± 0.012 | 0.282 ± 0.017 | 0.158 ± 0.042 |
| str_matrix_chain_multiplication_100 | **6.578 ± 0.143** | 7.572 ± 0.179 | 10.831 ± 0.177 | 15.298 ± 0.692 | 14.298 ± 0.528 |
| str_mps_varying_inner_product_200 | **25.419 ± 0.369** | 28.640 ± 0.411 | 26.326 ± 1.412 | 31.038 ± 1.106 | 33.672 ± 8.794 |
| str_nw_mera_closed_120 | **686.706 ± 11.019** | 748.762 ± 16.321 | 964.048 ± 8.779 | 1175.274 ± 23.679 | 1229.841 ± 57.531 |
| str_nw_mera_open_26 | 632.133 ± 12.483 | 729.050 ± 8.822 | **588.950 ± 23.455** | 947.140 ± 24.732 | 1214.335 ± 37.434 |
| tensornetwork_permutation_focus_step409_316 | **183.916 ± 1.557** | 216.216 ± 17.589 | 348.056 ± 16.006 | 400.450 ± 10.647 | 568.986 ± 39.124 |
| tensornetwork_permutation_light_415 | 184.415 ± 0.957 | **167.453 ± 2.026** | 341.249 ± 3.945 | 421.632 ± 18.488 | 548.615 ± 29.698 |

##### Strategy: opt_size

Median ± IQR (ms). JULIA_NUM_THREADS=4, OMP_NUM_THREADS=4, RAYON_NUM_THREADS=4.

| Instance | tenferro-rs trace mode (ms) | tenferro-rs eager mode (ms) | PyTorch Python (ms) | JAX Python (XLA CPU dot) (ms) | OMEinsum.jl OpenBLAS (ms) |
|---|---:|---:|---:|---:|---:|
| bin_batched_matmul_b32_m128_n128_k128 | 1.592 ± 0.026 | **1.572 ± 0.039** | 2.352 ± 0.097 | 2.967 ± 0.647 | 8.105 ± 5.317 |
| bin_batched_matmul_b32_m64_n64_k64 | 0.481 ± 0.018 | 0.458 ± 0.014 | **0.382 ± 0.014** | 0.802 ± 0.031 | 0.926 ± 0.090 |
| bin_batched_outer_product_compact_j16_k16_o64_t64 | 0.325 ± 0.017 | 0.329 ± 0.020 | **0.196 ± 0.037** | 0.478 ± 0.032 | 2.201 ± 3.409 |
| bin_batched_outer_product_noncompact_j16_k16_o64_t64 | 0.303 ± 0.014 | 0.321 ± 0.015 | **0.179 ± 0.045** | 0.461 ± 0.041 | 4.777 ± 4.532 |
| bin_elementwise_mul_2048x2048 | 0.886 ± 0.021 | **0.874 ± 0.019** | 5.947 ± 0.105 | 9.637 ± 0.208 | 16.977 ± 12.990 |
| bin_elementwise_mul_512x512 | 0.143 ± 0.032 | **0.137 ± 0.018** | 0.158 ± 0.052 | 0.408 ± 0.038 | 0.165 ± 0.040 |
| bin_matmul_1024 | 22.847 ± 0.147 | **22.788 ± 0.113** | 36.093 ± 0.431 | 36.259 ± 0.577 | 45.356 ± 11.831 |
| bin_matmul_256 | **0.395 ± 0.013** | 0.396 ± 0.012 | 0.866 ± 0.013 | 0.839 ± 0.049 | 0.962 ± 0.036 |
| bin_omeinsum_batched_matmul_8x8_batch_4 | 0.019 ± 0.004 | **0.008 ± 0.000** | 0.052 ± 0.004 | 0.193 ± 0.016 | 0.013 ± 0.002 |
| bin_omeinsum_high_d_12x12_contract_4_batch_4 | 0.054 ± 0.004 | **0.039 ± 0.003** | 0.224 ± 0.015 | 0.246 ± 0.030 | 0.084 ± 0.029 |
| bin_omeinsum_matmul_10x10 | 0.023 ± 0.004 | **0.010 ± 0.000** | 0.048 ± 0.004 | 0.145 ± 0.013 | 0.027 ± 0.002 |
| bin_outer_product_4096 | 22.447 ± 0.388 | 22.404 ± 0.403 | **18.993 ± 0.256** | 30.148 ± 0.248 | 295.311 ± 31.501 |
| bin_permuted_r4_abcd_dbef_acef_d32 | 24.937 ± 0.309 | **24.906 ± 0.182** | 30.159 ± 0.261 | 38.032 ± 1.320 | 44.458 ± 19.073 |
| gm_queen5_5_3.wcsp | **1025.541 ± 6.659** | 1128.824 ± 16.125 | 1140.734 ± 13.660 | 1870.265 ± 19.256 | 3034.858 ± 72.901 |
| lm_batch_likelihood_brackets_4_4d | 18.380 ± 0.419 | 21.452 ± 0.088 | **17.784 ± 0.215** | 23.889 ± 1.540 | 43.568 ± 6.681 |
| lm_batch_likelihood_sentence_3_12d | **29.078 ± 0.232** | 50.163 ± 0.397 | 33.538 ± 0.314 | 57.387 ± 5.816 | 87.198 ± 44.653 |
| lm_batch_likelihood_sentence_4_4d | **16.773 ± 0.180** | 71.460 ± 11.089 | 18.576 ± 0.233 | 23.219 ± 1.291 | 47.127 ± 29.318 |
| nary_matmul_chain_64 | 0.070 ± 0.010 | **0.063 ± 0.001** | 0.090 ± 0.012 | 0.282 ± 0.017 | 0.158 ± 0.042 |
| str_matrix_chain_multiplication_100 | **6.822 ± 0.162** | 32.290 ± 6.063 | 10.925 ± 0.201 | 15.609 ± 1.040 | 14.450 ± 4.821 |
| str_mps_varying_inner_product_200 | 28.822 ± 0.330 | 32.006 ± 0.411 | 28.542 ± 0.576 | 31.879 ± 1.619 | **24.089 ± 2.098** |
| str_nw_mera_closed_120 | 721.578 ± 5.302 | **677.731 ± 16.275** | 773.273 ± 12.741 | 999.721 ± 28.415 | 928.676 ± 53.974 |
| str_nw_mera_open_26 | 636.064 ± 11.039 | 745.533 ± 15.074 | **596.025 ± 17.965** | 965.284 ± 20.726 | 1182.866 ± 44.362 |
| tensornetwork_permutation_focus_step409_316 | **183.916 ± 1.557** | 216.216 ± 17.589 | 348.056 ± 16.006 | 400.450 ± 10.647 | 568.986 ± 39.124 |
| tensornetwork_permutation_light_415 | 184.415 ± 0.957 | **167.453 ± 2.026** | 341.249 ± 3.945 | 421.632 ± 18.488 | 548.615 ± 29.698 |
