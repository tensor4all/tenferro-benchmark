# CPU Einsum Benchmark Results

- Target profile: `amd-cpu`
- tenferro-rs commit: `4a9a7fdca885c1717fdf5a7c7c6246920e796dcd`
- Benchmark commit: `6aeb4af3cbe6d1c282837e2c0b069c2caa56910d`

Generated from the explicit runs below; each section retains its own provenance and thread settings.

## Threads: 1

Source report: `data/results/amd-cpu/cpu/einsum/20261224_175223/report.md`.


- Suite: `cpu/einsum`
- Target profile: `amd-cpu`
- Suite file: `benchmarks/cpu/einsum.yaml`
- Run metadata: `data/results/amd-cpu/cpu/einsum/20261224_175223/run.yaml`
- Timestamp: `2026-12-24T17:52:23.037517+00:00`

Latest run: `./scripts/run_all.sh 1`.

This file is generated from one suite run under `data/results/amd-cpu/cpu/einsum/20261224_175223`.

- tenferro-rs commit: `4a9a7fdca885c1717fdf5a7c7c6246920e796dcd`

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

- `data/results/amd-cpu/cpu/einsum/20261224_175223/jax_cpu_t1_20261224_175223.log`
- `data/results/amd-cpu/cpu/einsum/20261224_175223/julia_omeinsum_t1_20261224_175223.log`
- `data/results/amd-cpu/cpu/einsum/20261224_175223/pytorch_cpu_t1_20261224_175223.log`
- `data/results/amd-cpu/cpu/einsum/20261224_175223/tenferro_eager_t1_20261224_175223.log`
- `data/results/amd-cpu/cpu/einsum/20261224_175223/tenferro_trace_t1_20261224_175223.log`

##### Strategy: opt_flops

Median ± IQR (ms). JULIA_NUM_THREADS=1, OMP_NUM_THREADS=1, RAYON_NUM_THREADS=1.

| Instance | tenferro-rs trace mode (ms) | tenferro-rs eager mode (ms) | PyTorch Python (ms) | JAX Python (XLA CPU dot) (ms) | OMEinsum.jl OpenBLAS (ms) |
|---|---:|---:|---:|---:|---:|
| bin_batched_matmul_b32_m128_n128_k128 | 2.911 ± 0.015 | **2.908 ± 0.015** | 4.081 ± 0.039 | 4.317 ± 0.092 | 9.554 ± 6.489 |
| bin_batched_matmul_b32_m64_n64_k64 | 0.406 ± 0.010 | **0.401 ± 0.011** | 0.656 ± 0.021 | 0.828 ± 0.013 | 0.921 ± 0.062 |
| bin_batched_outer_product_compact_j16_k16_o64_t64 | 0.742 ± 0.009 | 0.737 ± 0.004 | **0.220 ± 0.023** | 0.591 ± 0.029 | 0.719 ± 0.110 |
| bin_batched_outer_product_noncompact_j16_k16_o64_t64 | 0.986 ± 0.011 | 0.740 ± 0.006 | **0.220 ± 0.022** | 0.594 ± 0.024 | 4.907 ± 5.622 |
| bin_elementwise_mul_2048x2048 | **1.751 ± 0.065** | 1.769 ± 0.081 | 16.201 ± 0.296 | 17.842 ± 0.289 | 17.778 ± 4.250 |
| bin_elementwise_mul_512x512 | 0.125 ± 0.001 | **0.120 ± 0.012** | 0.144 ± 0.008 | 0.382 ± 0.034 | 0.167 ± 0.022 |
| bin_matmul_1024 | 47.804 ± 0.126 | **47.747 ± 0.368** | 59.459 ± 0.231 | 62.214 ± 1.172 | 76.533 ± 13.102 |
| bin_matmul_256 | 0.766 ± 0.004 | **0.754 ± 0.011** | 1.335 ± 0.015 | 1.214 ± 0.015 | 1.260 ± 0.360 |
| bin_omeinsum_batched_matmul_8x8_batch_4 | 0.009 ± 0.001 | **0.005 ± 0.000** | 0.035 ± 0.006 | 0.194 ± 0.021 | 0.013 ± 0.001 |
| bin_omeinsum_high_d_12x12_contract_4_batch_4 | 0.034 ± 0.004 | **0.027 ± 0.001** | 0.144 ± 0.007 | 0.274 ± 0.036 | 0.050 ± 0.017 |
| bin_omeinsum_matmul_10x10 | 0.011 ± 0.001 | **0.006 ± 0.004** | 0.034 ± 0.004 | 0.179 ± 0.026 | 0.024 ± 0.001 |
| bin_outer_product_4096 | 64.154 ± 0.999 | 63.825 ± 0.664 | **54.492 ± 0.223** | 56.377 ± 0.729 | 321.470 ± 51.938 |
| bin_permuted_r4_abcd_dbef_acef_d32 | **48.394 ± 0.201** | 48.699 ± 0.354 | 60.488 ± 0.221 | 65.798 ± 2.462 | 67.556 ± 5.323 |
| gm_queen5_5_3.wcsp | 6077.085 ± 81.620 | **5511.843 ± 94.873** | 6155.022 ± 23.809 | 7950.267 ± 83.977 | 8995.667 ± 90.325 |
| lm_batch_likelihood_brackets_4_4d | 24.052 ± 0.531 | 31.436 ± 0.400 | 35.428 ± 0.746 | **14.832 ± 0.798** | 35.652 ± 12.442 |
| lm_batch_likelihood_sentence_3_12d | **52.329 ± 0.515** | 87.866 ± 1.681 | 66.270 ± 0.588 | 98.429 ± 3.331 | 81.238 ± 16.473 |
| lm_batch_likelihood_sentence_4_4d | 28.544 ± 0.239 | 33.536 ± 0.329 | 37.619 ± 1.035 | **16.414 ± 0.550** | 34.514 ± 5.187 |
| nary_matmul_chain_64 | 0.040 ± 0.011 | **0.033 ± 0.014** | 0.082 ± 0.012 | 0.195 ± 0.019 | 0.073 ± 0.003 |
| str_matrix_chain_multiplication_100 | **11.297 ± 0.482** | 11.521 ± 0.090 | 15.737 ± 0.204 | 14.686 ± 0.340 | 16.546 ± 2.468 |
| str_mps_varying_inner_product_200 | 14.062 ± 0.126 | **13.972 ± 0.370** | 25.874 ± 0.290 | 23.282 ± 0.408 | 24.983 ± 1.149 |
| str_nw_mera_closed_120 | **1317.734 ± 4.716** | 1399.185 ± 4.523 | 1989.783 ± 11.468 | 2476.231 ± 10.905 | 1860.065 ± 19.022 |
| str_nw_mera_open_26 | **1066.932 ± 5.264** | 1475.714 ± 9.364 | 1205.837 ± 7.486 | 1946.791 ± 6.942 | 1644.611 ± 17.116 |
| tensornetwork_permutation_focus_step409_316 | **291.864 ± 2.911** | 417.163 ± 3.043 | 875.419 ± 5.547 | 740.980 ± 29.205 | 591.097 ± 28.644 |
| tensornetwork_permutation_light_415 | **286.395 ± 1.203** | 353.361 ± 2.217 | 839.799 ± 1.273 | 731.974 ± 21.352 | 591.671 ± 30.822 |

##### Strategy: opt_size

Median ± IQR (ms). JULIA_NUM_THREADS=1, OMP_NUM_THREADS=1, RAYON_NUM_THREADS=1.

| Instance | tenferro-rs trace mode (ms) | tenferro-rs eager mode (ms) | PyTorch Python (ms) | JAX Python (XLA CPU dot) (ms) | OMEinsum.jl OpenBLAS (ms) |
|---|---:|---:|---:|---:|---:|
| bin_batched_matmul_b32_m128_n128_k128 | 2.911 ± 0.015 | **2.908 ± 0.015** | 4.081 ± 0.039 | 4.317 ± 0.092 | 9.554 ± 6.489 |
| bin_batched_matmul_b32_m64_n64_k64 | 0.406 ± 0.010 | **0.401 ± 0.011** | 0.656 ± 0.021 | 0.828 ± 0.013 | 0.921 ± 0.062 |
| bin_batched_outer_product_compact_j16_k16_o64_t64 | 0.742 ± 0.009 | 0.737 ± 0.004 | **0.220 ± 0.023** | 0.591 ± 0.029 | 0.719 ± 0.110 |
| bin_batched_outer_product_noncompact_j16_k16_o64_t64 | 0.986 ± 0.011 | 0.740 ± 0.006 | **0.220 ± 0.022** | 0.594 ± 0.024 | 4.907 ± 5.622 |
| bin_elementwise_mul_2048x2048 | **1.751 ± 0.065** | 1.769 ± 0.081 | 16.201 ± 0.296 | 17.842 ± 0.289 | 17.778 ± 4.250 |
| bin_elementwise_mul_512x512 | 0.125 ± 0.001 | **0.120 ± 0.012** | 0.144 ± 0.008 | 0.382 ± 0.034 | 0.167 ± 0.022 |
| bin_matmul_1024 | 47.804 ± 0.126 | **47.747 ± 0.368** | 59.459 ± 0.231 | 62.214 ± 1.172 | 76.533 ± 13.102 |
| bin_matmul_256 | 0.766 ± 0.004 | **0.754 ± 0.011** | 1.335 ± 0.015 | 1.214 ± 0.015 | 1.260 ± 0.360 |
| bin_omeinsum_batched_matmul_8x8_batch_4 | 0.009 ± 0.001 | **0.005 ± 0.000** | 0.035 ± 0.006 | 0.194 ± 0.021 | 0.013 ± 0.001 |
| bin_omeinsum_high_d_12x12_contract_4_batch_4 | 0.034 ± 0.004 | **0.027 ± 0.001** | 0.144 ± 0.007 | 0.274 ± 0.036 | 0.050 ± 0.017 |
| bin_omeinsum_matmul_10x10 | 0.011 ± 0.001 | **0.006 ± 0.004** | 0.034 ± 0.004 | 0.179 ± 0.026 | 0.024 ± 0.001 |
| bin_outer_product_4096 | 64.154 ± 0.999 | 63.825 ± 0.664 | **54.492 ± 0.223** | 56.377 ± 0.729 | 321.470 ± 51.938 |
| bin_permuted_r4_abcd_dbef_acef_d32 | **48.394 ± 0.201** | 48.699 ± 0.354 | 60.488 ± 0.221 | 65.798 ± 2.462 | 67.556 ± 5.323 |
| gm_queen5_5_3.wcsp | **2196.760 ± 17.395** | 2213.979 ± 18.949 | 2386.271 ± 12.501 | 2744.212 ± 39.148 | 3266.937 ± 79.925 |
| lm_batch_likelihood_brackets_4_4d | 27.081 ± 0.483 | 29.673 ± 0.361 | 35.870 ± 1.070 | **15.105 ± 0.461** | 35.408 ± 43.467 |
| lm_batch_likelihood_sentence_3_12d | **55.573 ± 0.337** | 112.848 ± 1.369 | 65.785 ± 0.536 | 97.532 ± 2.841 | 98.001 ± 35.858 |
| lm_batch_likelihood_sentence_4_4d | 26.261 ± 0.224 | 33.846 ± 0.399 | 38.081 ± 0.365 | **15.940 ± 0.694** | 35.790 ± 33.920 |
| nary_matmul_chain_64 | 0.040 ± 0.011 | **0.033 ± 0.014** | 0.082 ± 0.012 | 0.195 ± 0.019 | 0.073 ± 0.003 |
| str_matrix_chain_multiplication_100 | 13.343 ± 0.316 | **13.220 ± 0.521** | 15.952 ± 0.310 | 14.550 ± 0.099 | 16.495 ± 1.025 |
| str_mps_varying_inner_product_200 | 15.079 ± 0.166 | **15.039 ± 0.144** | 25.493 ± 0.253 | 24.279 ± 0.642 | 24.909 ± 9.938 |
| str_nw_mera_closed_120 | 1317.112 ± 3.734 | **1267.509 ± 14.209** | 1529.148 ± 8.695 | 2048.579 ± 20.998 | 1506.741 ± 28.633 |
| str_nw_mera_open_26 | **1070.364 ± 2.851** | 1474.657 ± 10.492 | 1233.559 ± 3.399 | 2008.554 ± 9.637 | 1625.616 ± 35.098 |
| tensornetwork_permutation_focus_step409_316 | **291.864 ± 2.911** | 417.163 ± 3.043 | 875.419 ± 5.547 | 740.980 ± 29.205 | 591.097 ± 28.644 |
| tensornetwork_permutation_light_415 | **286.395 ± 1.203** | 353.361 ± 2.217 | 839.799 ± 1.273 | 731.974 ± 21.352 | 591.671 ± 30.822 |

## Threads: 4

Source report: `data/results/amd-cpu/cpu/einsum/20261224_183337/report.md`.


- Suite: `cpu/einsum`
- Target profile: `amd-cpu`
- Suite file: `benchmarks/cpu/einsum.yaml`
- Run metadata: `data/results/amd-cpu/cpu/einsum/20261224_183337/run.yaml`
- Timestamp: `2026-12-24T18:33:37.807215+00:00`

Latest run: `./scripts/run_all.sh 4`.

This file is generated from one suite run under `data/results/amd-cpu/cpu/einsum/20261224_183337`.

- tenferro-rs commit: `4a9a7fdca885c1717fdf5a7c7c6246920e796dcd`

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

- `data/results/amd-cpu/cpu/einsum/20261224_183337/jax_cpu_t4_20261224_183337.log`
- `data/results/amd-cpu/cpu/einsum/20261224_183337/julia_omeinsum_t4_20261224_183337.log`
- `data/results/amd-cpu/cpu/einsum/20261224_183337/pytorch_cpu_t4_20261224_183337.log`
- `data/results/amd-cpu/cpu/einsum/20261224_183337/tenferro_eager_t4_20261224_183337.log`
- `data/results/amd-cpu/cpu/einsum/20261224_183337/tenferro_trace_t4_20261224_183337.log`

##### Strategy: opt_flops

Median ± IQR (ms). JULIA_NUM_THREADS=4, OMP_NUM_THREADS=4, RAYON_NUM_THREADS=4.

| Instance | tenferro-rs trace mode (ms) | tenferro-rs eager mode (ms) | PyTorch Python (ms) | JAX Python (XLA CPU dot) (ms) | OMEinsum.jl OpenBLAS (ms) |
|---|---:|---:|---:|---:|---:|
| bin_batched_matmul_b32_m128_n128_k128 | **1.582 ± 0.047** | 8.139 ± 6.342 | 2.321 ± 1.781 | 2.852 ± 0.633 | 12.507 ± 3.291 |
| bin_batched_matmul_b32_m64_n64_k64 | **0.256 ± 0.014** | 1.878 ± 1.616 | 0.390 ± 0.070 | 0.782 ± 0.009 | 0.837 ± 0.751 |
| bin_batched_outer_product_compact_j16_k16_o64_t64 | 0.323 ± 0.020 | 1.944 ± 0.040 | **0.222 ± 0.013** | 0.449 ± 0.033 | 3.831 ± 1.418 |
| bin_batched_outer_product_noncompact_j16_k16_o64_t64 | 0.299 ± 0.015 | 1.936 ± 0.038 | **0.211 ± 0.030** | 0.440 ± 0.031 | 5.901 ± 4.035 |
| bin_elementwise_mul_2048x2048 | **0.849 ± 0.019** | 4.017 ± 3.088 | 5.900 ± 0.236 | 9.430 ± 0.192 | 18.313 ± 0.294 |
| bin_elementwise_mul_512x512 | **0.149 ± 0.016** | 0.153 ± 0.033 | 0.166 ± 0.023 | 0.373 ± 0.027 | 0.174 ± 0.756 |
| bin_matmul_1024 | **22.973 ± 0.167** | 26.900 ± 0.862 | 35.708 ± 0.379 | 35.804 ± 0.382 | 50.771 ± 10.738 |
| bin_matmul_256 | **0.390 ± 0.013** | 1.979 ± 1.567 | 0.867 ± 0.013 | 0.861 ± 0.059 | 0.920 ± 0.026 |
| bin_omeinsum_batched_matmul_8x8_batch_4 | 0.015 ± 0.001 | **0.009 ± 0.000** | 0.053 ± 0.011 | 0.190 ± 0.021 | 0.013 ± 0.001 |
| bin_omeinsum_high_d_12x12_contract_4_batch_4 | 0.046 ± 0.003 | **0.040 ± 0.003** | 0.220 ± 0.022 | 0.297 ± 0.033 | 0.084 ± 0.034 |
| bin_omeinsum_matmul_10x10 | 0.018 ± 0.001 | **0.010 ± 0.000** | 0.049 ± 0.003 | 0.193 ± 0.039 | 0.026 ± 0.001 |
| bin_outer_product_4096 | 24.368 ± 1.226 | 23.859 ± 0.602 | **19.152 ± 0.213** | 29.764 ± 0.432 | 301.605 ± 33.790 |
| bin_permuted_r4_abcd_dbef_acef_d32 | 24.091 ± 0.084 | **23.855 ± 0.318** | 29.757 ± 0.639 | 38.372 ± 1.143 | 40.472 ± 9.672 |
| gm_queen5_5_3.wcsp | 3093.084 ± 25.380 | 3946.928 ± 65.914 | **2674.444 ± 19.845** | 5195.054 ± 90.656 | 8439.276 ± 209.127 |
| lm_batch_likelihood_brackets_4_4d | 17.548 ± 0.149 | 22.444 ± 0.231 | **16.813 ± 0.282** | 23.112 ± 1.360 | 35.333 ± 9.310 |
| lm_batch_likelihood_sentence_3_12d | **28.529 ± 0.282** | 51.263 ± 1.197 | 58.348 ± 1.446 | 53.258 ± 6.721 | 72.654 ± 13.403 |
| lm_batch_likelihood_sentence_4_4d | 19.433 ± 0.175 | 23.533 ± 0.287 | **17.476 ± 0.408** | 23.099 ± 1.427 | 43.301 ± 11.819 |
| nary_matmul_chain_64 | 0.050 ± 0.001 | **0.047 ± 0.001** | 0.092 ± 0.003 | 0.278 ± 0.010 | 0.128 ± 0.050 |
| str_matrix_chain_multiplication_100 | **6.125 ± 0.433** | 7.524 ± 0.141 | 10.921 ± 0.109 | 15.388 ± 0.521 | 14.816 ± 12.812 |
| str_mps_varying_inner_product_200 | **23.677 ± 0.300** | 27.199 ± 0.866 | 26.111 ± 0.471 | 31.400 ± 1.337 | 24.314 ± 1.345 |
| str_nw_mera_closed_120 | **687.388 ± 12.266** | 743.730 ± 14.721 | 955.519 ± 12.818 | 1166.009 ± 36.384 | 1207.954 ± 35.187 |
| str_nw_mera_open_26 | 624.399 ± 12.687 | 722.372 ± 11.139 | **589.185 ± 11.139** | 936.069 ± 19.092 | 1204.195 ± 42.103 |
| tensornetwork_permutation_focus_step409_316 | **182.185 ± 0.636** | 200.269 ± 1.475 | 345.320 ± 17.144 | 399.176 ± 10.366 | 546.094 ± 34.629 |
| tensornetwork_permutation_light_415 | 181.514 ± 1.005 | **162.428 ± 5.414** | 342.909 ± 10.438 | 411.026 ± 16.657 | 534.302 ± 37.973 |

##### Strategy: opt_size

Median ± IQR (ms). JULIA_NUM_THREADS=4, OMP_NUM_THREADS=4, RAYON_NUM_THREADS=4.

| Instance | tenferro-rs trace mode (ms) | tenferro-rs eager mode (ms) | PyTorch Python (ms) | JAX Python (XLA CPU dot) (ms) | OMEinsum.jl OpenBLAS (ms) |
|---|---:|---:|---:|---:|---:|
| bin_batched_matmul_b32_m128_n128_k128 | **1.582 ± 0.047** | 8.139 ± 6.342 | 2.321 ± 1.781 | 2.852 ± 0.633 | 12.507 ± 3.291 |
| bin_batched_matmul_b32_m64_n64_k64 | **0.256 ± 0.014** | 1.878 ± 1.616 | 0.390 ± 0.070 | 0.782 ± 0.009 | 0.837 ± 0.751 |
| bin_batched_outer_product_compact_j16_k16_o64_t64 | 0.323 ± 0.020 | 1.944 ± 0.040 | **0.222 ± 0.013** | 0.449 ± 0.033 | 3.831 ± 1.418 |
| bin_batched_outer_product_noncompact_j16_k16_o64_t64 | 0.299 ± 0.015 | 1.936 ± 0.038 | **0.211 ± 0.030** | 0.440 ± 0.031 | 5.901 ± 4.035 |
| bin_elementwise_mul_2048x2048 | **0.849 ± 0.019** | 4.017 ± 3.088 | 5.900 ± 0.236 | 9.430 ± 0.192 | 18.313 ± 0.294 |
| bin_elementwise_mul_512x512 | **0.149 ± 0.016** | 0.153 ± 0.033 | 0.166 ± 0.023 | 0.373 ± 0.027 | 0.174 ± 0.756 |
| bin_matmul_1024 | **22.973 ± 0.167** | 26.900 ± 0.862 | 35.708 ± 0.379 | 35.804 ± 0.382 | 50.771 ± 10.738 |
| bin_matmul_256 | **0.390 ± 0.013** | 1.979 ± 1.567 | 0.867 ± 0.013 | 0.861 ± 0.059 | 0.920 ± 0.026 |
| bin_omeinsum_batched_matmul_8x8_batch_4 | 0.015 ± 0.001 | **0.009 ± 0.000** | 0.053 ± 0.011 | 0.190 ± 0.021 | 0.013 ± 0.001 |
| bin_omeinsum_high_d_12x12_contract_4_batch_4 | 0.046 ± 0.003 | **0.040 ± 0.003** | 0.220 ± 0.022 | 0.297 ± 0.033 | 0.084 ± 0.034 |
| bin_omeinsum_matmul_10x10 | 0.018 ± 0.001 | **0.010 ± 0.000** | 0.049 ± 0.003 | 0.193 ± 0.039 | 0.026 ± 0.001 |
| bin_outer_product_4096 | 24.368 ± 1.226 | 23.859 ± 0.602 | **19.152 ± 0.213** | 29.764 ± 0.432 | 301.605 ± 33.790 |
| bin_permuted_r4_abcd_dbef_acef_d32 | 24.091 ± 0.084 | **23.855 ± 0.318** | 29.757 ± 0.639 | 38.372 ± 1.143 | 40.472 ± 9.672 |
| gm_queen5_5_3.wcsp | **1020.191 ± 3.360** | 1102.010 ± 11.154 | 1102.631 ± 21.368 | 1847.915 ± 28.741 | 3032.325 ± 80.355 |
| lm_batch_likelihood_brackets_4_4d | **17.784 ± 0.262** | 21.134 ± 0.392 | 17.925 ± 0.223 | 24.017 ± 1.363 | 43.750 ± 3.670 |
| lm_batch_likelihood_sentence_3_12d | **29.009 ± 0.478** | 59.276 ± 0.946 | 32.898 ± 0.248 | 60.315 ± 6.057 | 98.518 ± 37.011 |
| lm_batch_likelihood_sentence_4_4d | **16.713 ± 0.161** | 22.020 ± 0.124 | 18.254 ± 0.290 | 23.550 ± 1.383 | 47.905 ± 42.568 |
| nary_matmul_chain_64 | 0.050 ± 0.001 | **0.047 ± 0.001** | 0.092 ± 0.003 | 0.278 ± 0.010 | 0.128 ± 0.050 |
| str_matrix_chain_multiplication_100 | **7.039 ± 0.146** | 8.449 ± 0.345 | 10.902 ± 0.137 | 15.775 ± 1.843 | 14.315 ± 0.546 |
| str_mps_varying_inner_product_200 | **27.882 ± 0.222** | 30.902 ± 0.729 | 28.766 ± 0.345 | 30.890 ± 1.167 | 28.537 ± 6.126 |
| str_nw_mera_closed_120 | 718.028 ± 7.443 | **671.614 ± 5.409** | 769.579 ± 13.897 | 993.623 ± 25.782 | 928.319 ± 31.314 |
| str_nw_mera_open_26 | 635.395 ± 13.238 | 725.704 ± 13.976 | **598.661 ± 12.207** | 957.337 ± 40.547 | 1200.716 ± 24.251 |
| tensornetwork_permutation_focus_step409_316 | **182.185 ± 0.636** | 200.269 ± 1.475 | 345.320 ± 17.144 | 399.176 ± 10.366 | 546.094 ± 34.629 |
| tensornetwork_permutation_light_415 | 181.514 ± 1.005 | **162.428 ± 5.414** | 342.909 ± 10.438 | 411.026 ± 16.657 | 534.302 ± 37.973 |
