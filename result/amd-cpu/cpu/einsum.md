# CPU Einsum Benchmark Results

- Target profile: `amd-cpu`
- tenferro-rs commit: `4a9a7fdca885c1717fdf5a7c7c6246920e796dcd`
- Benchmark commit: `b62bce6cd566bb446e35f6fb3158c8216f58cb3e`

Generated from the explicit runs below; each section retains its own provenance and thread settings.

## Threads: 1

Source report: `data/results/amd-cpu/cpu/einsum/20261221_175255/report.md`.


- Suite: `cpu/einsum`
- Target profile: `amd-cpu`
- Suite file: `benchmarks/cpu/einsum.yaml`
- Run metadata: `data/results/amd-cpu/cpu/einsum/20261221_175255/run.yaml`
- Timestamp: `2026-12-21T17:52:55.128914+00:00`

Latest run: `./scripts/run_all.sh 1`.

This file is generated from one suite run under `data/results/amd-cpu/cpu/einsum/20261221_175255`.

- tenferro-rs commit: `4a9a7fdca885c1717fdf5a7c7c6246920e796dcd`

### CPU Information

- Model: `AMD EPYC 9V45 96-Core Processor`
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

- `data/results/amd-cpu/cpu/einsum/20261221_175255/jax_cpu_t1_20261221_175255.log`
- `data/results/amd-cpu/cpu/einsum/20261221_175255/julia_omeinsum_t1_20261221_175255.log`
- `data/results/amd-cpu/cpu/einsum/20261221_175255/pytorch_cpu_t1_20261221_175255.log`
- `data/results/amd-cpu/cpu/einsum/20261221_175255/tenferro_eager_t1_20261221_175255.log`
- `data/results/amd-cpu/cpu/einsum/20261221_175255/tenferro_trace_t1_20261221_175255.log`

##### Strategy: opt_flops

Median ± IQR (ms). JULIA_NUM_THREADS=1, OMP_NUM_THREADS=1, RAYON_NUM_THREADS=1.

| Instance | tenferro-rs trace mode (ms) | tenferro-rs eager mode (ms) | PyTorch Python (ms) | JAX Python (XLA CPU dot) (ms) | OMEinsum.jl OpenBLAS (ms) |
|---|---:|---:|---:|---:|---:|
| bin_batched_matmul_b32_m128_n128_k128 | 1.463 ± 0.013 | **1.439 ± 0.010** | 4.085 ± 0.096 | 3.730 ± 0.161 | 8.297 ± 6.072 |
| bin_batched_matmul_b32_m64_n64_k64 | 0.194 ± 0.001 | **0.185 ± 0.002** | 0.523 ± 0.027 | 0.617 ± 0.033 | 0.487 ± 1.376 |
| bin_batched_outer_product_compact_j16_k16_o64_t64 | 0.612 ± 0.012 | 0.596 ± 0.018 | **0.114 ± 0.011** | 0.375 ± 0.030 | 3.607 ± 1.812 |
| bin_batched_outer_product_noncompact_j16_k16_o64_t64 | 0.786 ± 0.010 | 0.594 ± 0.011 | **0.112 ± 0.017** | 0.341 ± 0.031 | 5.521 ± 5.697 |
| bin_elementwise_mul_2048x2048 | 1.732 ± 0.119 | **1.616 ± 0.039** | 14.362 ± 0.237 | 18.211 ± 1.392 | 19.517 ± 6.277 |
| bin_elementwise_mul_512x512 | 0.073 ± 0.013 | **0.067 ± 0.010** | 0.091 ± 0.007 | 0.238 ± 0.026 | 0.111 ± 0.861 |
| bin_matmul_1024 | **21.607 ± 0.762** | 22.978 ± 0.641 | 55.158 ± 1.584 | 53.206 ± 0.742 | 55.148 ± 7.052 |
| bin_matmul_256 | 0.359 ± 0.017 | **0.356 ± 0.015** | 1.096 ± 0.041 | 0.912 ± 0.014 | 1.724 ± 0.945 |
| bin_omeinsum_batched_matmul_8x8_batch_4 | 0.006 ± 0.000 | **0.004 ± 0.000** | 0.018 ± 0.002 | 0.109 ± 0.008 | 0.011 ± 0.001 |
| bin_omeinsum_high_d_12x12_contract_4_batch_4 | 0.017 ± 0.000 | **0.016 ± 0.000** | 0.086 ± 0.003 | 0.172 ± 0.018 | 0.072 ± 0.021 |
| bin_omeinsum_matmul_10x10 | 0.007 ± 0.000 | **0.006 ± 0.000** | 0.017 ± 0.000 | 0.085 ± 0.015 | 0.020 ± 0.001 |
| bin_outer_product_4096 | 56.157 ± 1.541 | 58.078 ± 1.467 | **51.400 ± 1.623** | 56.431 ± 2.562 | 303.658 ± 55.517 |
| bin_permuted_r4_abcd_dbef_acef_d32 | **23.071 ± 0.672** | 23.116 ± 0.555 | 58.052 ± 2.483 | 55.044 ± 1.368 | 47.014 ± 9.637 |
| gm_queen5_5_3.wcsp | 5490.371 ± 109.555 | **5218.596 ± 66.764** | 6309.153 ± 668.813 | 5566.083 ± 108.531 | 9624.564 ± 812.180 |
| lm_batch_likelihood_brackets_4_4d | 17.463 ± 2.321 | 24.587 ± 1.452 | 25.802 ± 0.520 | **15.002 ± 3.509** | 23.084 ± 21.126 |
| lm_batch_likelihood_sentence_3_12d | **33.209 ± 2.885** | 91.857 ± 4.430 | 64.488 ± 2.564 | 92.714 ± 1.299 | 60.528 ± 11.396 |
| lm_batch_likelihood_sentence_4_4d | 18.356 ± 0.355 | 25.387 ± 0.494 | 28.673 ± 0.516 | **14.886 ± 0.224** | 20.815 ± 5.013 |
| nary_matmul_chain_64 | 0.020 ± 0.000 | **0.017 ± 0.004** | 0.055 ± 0.016 | 0.112 ± 0.006 | 0.084 ± 0.032 |
| str_matrix_chain_multiplication_100 | **5.511 ± 0.146** | 5.937 ± 0.161 | 14.015 ± 0.212 | 12.331 ± 0.224 | 12.873 ± 0.750 |
| str_mps_varying_inner_product_200 | **10.861 ± 0.586** | 11.890 ± 0.711 | 21.218 ± 0.755 | 21.940 ± 3.770 | 22.347 ± 2.973 |
| str_nw_mera_closed_120 | **781.969 ± 16.763** | 890.816 ± 24.850 | 1964.940 ± 37.235 | 2097.033 ± 60.124 | 1514.041 ± 159.130 |
| str_nw_mera_open_26 | **678.926 ± 30.867** | 1031.131 ± 27.570 | 1252.799 ± 36.021 | 1764.040 ± 43.461 | 1466.512 ± 95.565 |
| tensornetwork_permutation_focus_step409_316 | **231.725 ± 3.867** | 383.769 ± 8.839 | 863.224 ± 15.113 | 718.977 ± 47.670 | 540.547 ± 117.995 |
| tensornetwork_permutation_light_415 | **231.424 ± 5.638** | 288.535 ± 10.167 | 824.772 ± 11.328 | 781.137 ± 25.057 | 546.055 ± 22.768 |

##### Strategy: opt_size

Median ± IQR (ms). JULIA_NUM_THREADS=1, OMP_NUM_THREADS=1, RAYON_NUM_THREADS=1.

| Instance | tenferro-rs trace mode (ms) | tenferro-rs eager mode (ms) | PyTorch Python (ms) | JAX Python (XLA CPU dot) (ms) | OMEinsum.jl OpenBLAS (ms) |
|---|---:|---:|---:|---:|---:|
| bin_batched_matmul_b32_m128_n128_k128 | 1.463 ± 0.013 | **1.439 ± 0.010** | 4.085 ± 0.096 | 3.730 ± 0.161 | 8.297 ± 6.072 |
| bin_batched_matmul_b32_m64_n64_k64 | 0.194 ± 0.001 | **0.185 ± 0.002** | 0.523 ± 0.027 | 0.617 ± 0.033 | 0.487 ± 1.376 |
| bin_batched_outer_product_compact_j16_k16_o64_t64 | 0.612 ± 0.012 | 0.596 ± 0.018 | **0.114 ± 0.011** | 0.375 ± 0.030 | 3.607 ± 1.812 |
| bin_batched_outer_product_noncompact_j16_k16_o64_t64 | 0.786 ± 0.010 | 0.594 ± 0.011 | **0.112 ± 0.017** | 0.341 ± 0.031 | 5.521 ± 5.697 |
| bin_elementwise_mul_2048x2048 | 1.732 ± 0.119 | **1.616 ± 0.039** | 14.362 ± 0.237 | 18.211 ± 1.392 | 19.517 ± 6.277 |
| bin_elementwise_mul_512x512 | 0.073 ± 0.013 | **0.067 ± 0.010** | 0.091 ± 0.007 | 0.238 ± 0.026 | 0.111 ± 0.861 |
| bin_matmul_1024 | **21.607 ± 0.762** | 22.978 ± 0.641 | 55.158 ± 1.584 | 53.206 ± 0.742 | 55.148 ± 7.052 |
| bin_matmul_256 | 0.359 ± 0.017 | **0.356 ± 0.015** | 1.096 ± 0.041 | 0.912 ± 0.014 | 1.724 ± 0.945 |
| bin_omeinsum_batched_matmul_8x8_batch_4 | 0.006 ± 0.000 | **0.004 ± 0.000** | 0.018 ± 0.002 | 0.109 ± 0.008 | 0.011 ± 0.001 |
| bin_omeinsum_high_d_12x12_contract_4_batch_4 | 0.017 ± 0.000 | **0.016 ± 0.000** | 0.086 ± 0.003 | 0.172 ± 0.018 | 0.072 ± 0.021 |
| bin_omeinsum_matmul_10x10 | 0.007 ± 0.000 | **0.006 ± 0.000** | 0.017 ± 0.000 | 0.085 ± 0.015 | 0.020 ± 0.001 |
| bin_outer_product_4096 | 56.157 ± 1.541 | 58.078 ± 1.467 | **51.400 ± 1.623** | 56.431 ± 2.562 | 303.658 ± 55.517 |
| bin_permuted_r4_abcd_dbef_acef_d32 | **23.071 ± 0.672** | 23.116 ± 0.555 | 58.052 ± 2.483 | 55.044 ± 1.368 | 47.014 ± 9.637 |
| gm_queen5_5_3.wcsp | **1634.345 ± 60.840** | 1940.748 ± 86.994 | 2794.442 ± 117.048 | 2123.266 ± 42.289 | 3349.903 ± 111.189 |
| lm_batch_likelihood_brackets_4_4d | 19.724 ± 0.758 | 22.631 ± 0.935 | 29.397 ± 0.814 | **14.183 ± 0.572** | 25.269 ± 26.557 |
| lm_batch_likelihood_sentence_3_12d | **43.237 ± 1.617** | 91.027 ± 2.581 | 66.908 ± 2.548 | 92.231 ± 2.474 | 73.421 ± 57.344 |
| lm_batch_likelihood_sentence_4_4d | 16.899 ± 0.494 | 26.194 ± 0.707 | 29.971 ± 0.479 | **14.961 ± 0.308** | 26.299 ± 14.196 |
| nary_matmul_chain_64 | 0.020 ± 0.000 | **0.017 ± 0.004** | 0.055 ± 0.016 | 0.112 ± 0.006 | 0.084 ± 0.032 |
| str_matrix_chain_multiplication_100 | **6.329 ± 0.035** | 6.453 ± 0.127 | 14.042 ± 0.369 | 13.439 ± 0.309 | 14.880 ± 1.429 |
| str_mps_varying_inner_product_200 | **12.322 ± 0.702** | 14.038 ± 0.456 | 18.987 ± 0.314 | 20.256 ± 1.605 | 21.588 ± 1.811 |
| str_nw_mera_closed_120 | 771.132 ± 19.460 | **730.457 ± 18.385** | 1619.037 ± 53.072 | 1739.779 ± 22.232 | 1272.293 ± 62.634 |
| str_nw_mera_open_26 | **688.949 ± 36.465** | 1013.630 ± 28.826 | 1278.867 ± 19.814 | 1826.791 ± 40.923 | 1487.220 ± 56.609 |
| tensornetwork_permutation_focus_step409_316 | **231.725 ± 3.867** | 383.769 ± 8.839 | 863.224 ± 15.113 | 718.977 ± 47.670 | 540.547 ± 117.995 |
| tensornetwork_permutation_light_415 | **231.424 ± 5.638** | 288.535 ± 10.167 | 824.772 ± 11.328 | 781.137 ± 25.057 | 546.055 ± 22.768 |

## Threads: 4

Source report: `data/results/amd-cpu/cpu/einsum/20261221_182951/report.md`.


- Suite: `cpu/einsum`
- Target profile: `amd-cpu`
- Suite file: `benchmarks/cpu/einsum.yaml`
- Run metadata: `data/results/amd-cpu/cpu/einsum/20261221_182951/run.yaml`
- Timestamp: `2026-12-21T18:29:51.667931+00:00`

Latest run: `./scripts/run_all.sh 4`.

This file is generated from one suite run under `data/results/amd-cpu/cpu/einsum/20261221_182951`.

- tenferro-rs commit: `4a9a7fdca885c1717fdf5a7c7c6246920e796dcd`

### CPU Information

- Model: `AMD EPYC 9V45 96-Core Processor`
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

- `data/results/amd-cpu/cpu/einsum/20261221_182951/jax_cpu_t4_20261221_182951.log`
- `data/results/amd-cpu/cpu/einsum/20261221_182951/julia_omeinsum_t4_20261221_182951.log`
- `data/results/amd-cpu/cpu/einsum/20261221_182951/pytorch_cpu_t4_20261221_182951.log`
- `data/results/amd-cpu/cpu/einsum/20261221_182951/tenferro_eager_t4_20261221_182951.log`
- `data/results/amd-cpu/cpu/einsum/20261221_182951/tenferro_trace_t4_20261221_182951.log`

##### Strategy: opt_flops

Median ± IQR (ms). JULIA_NUM_THREADS=4, OMP_NUM_THREADS=4, RAYON_NUM_THREADS=4.

| Instance | tenferro-rs trace mode (ms) | tenferro-rs eager mode (ms) | PyTorch Python (ms) | JAX Python (XLA CPU dot) (ms) | OMEinsum.jl OpenBLAS (ms) |
|---|---:|---:|---:|---:|---:|
| bin_batched_matmul_b32_m128_n128_k128 | 0.888 ± 0.011 | **0.876 ± 0.010** | 1.888 ± 2.383 | 2.195 ± 0.478 | 7.384 ± 4.030 |
| bin_batched_matmul_b32_m64_n64_k64 | 0.152 ± 0.002 | **0.142 ± 0.001** | 0.282 ± 0.015 | 0.596 ± 0.030 | 0.521 ± 0.175 |
| bin_batched_outer_product_compact_j16_k16_o64_t64 | 0.305 ± 0.019 | 0.294 ± 0.013 | **0.084 ± 0.006** | 0.316 ± 0.020 | 0.639 ± 1.098 |
| bin_batched_outer_product_noncompact_j16_k16_o64_t64 | 0.254 ± 0.017 | 0.290 ± 0.012 | **0.085 ± 0.004** | 0.309 ± 0.026 | 5.131 ± 3.733 |
| bin_elementwise_mul_2048x2048 | **0.795 ± 0.056** | 0.810 ± 0.038 | 5.201 ± 0.380 | 9.015 ± 0.092 | 17.111 ± 4.421 |
| bin_elementwise_mul_512x512 | 0.074 ± 0.002 | 0.079 ± 0.005 | **0.067 ± 0.007** | 0.228 ± 0.028 | 0.104 ± 0.737 |
| bin_matmul_1024 | 14.264 ± 0.249 | **14.174 ± 0.332** | 33.753 ± 1.008 | 23.897 ± 0.460 | 38.594 ± 9.740 |
| bin_matmul_256 | 0.218 ± 0.008 | **0.211 ± 0.004** | 0.730 ± 0.008 | 0.572 ± 0.077 | 0.592 ± 0.023 |
| bin_omeinsum_batched_matmul_8x8_batch_4 | 0.010 ± 0.000 | **0.006 ± 0.000** | 0.027 ± 0.001 | 0.098 ± 0.019 | 0.011 ± 0.004 |
| bin_omeinsum_high_d_12x12_contract_4_batch_4 | 0.035 ± 0.001 | **0.033 ± 0.000** | 0.129 ± 0.014 | 0.174 ± 0.033 | 0.035 ± 0.002 |
| bin_omeinsum_matmul_10x10 | 0.023 ± 0.000 | 0.018 ± 0.000 | 0.026 ± 0.002 | 0.084 ± 0.015 | **0.017 ± 0.001** |
| bin_outer_product_4096 | 20.040 ± 0.488 | 20.157 ± 0.415 | **15.833 ± 0.502** | 27.271 ± 0.745 | 235.576 ± 37.694 |
| bin_permuted_r4_abcd_dbef_acef_d32 | 13.255 ± 0.086 | **12.915 ± 0.124** | 28.996 ± 0.522 | 25.866 ± 0.704 | 32.177 ± 8.652 |
| gm_queen5_5_3.wcsp | 3114.796 ± 88.752 | 3457.080 ± 45.686 | **2809.097 ± 77.386** | 3445.614 ± 89.792 | 8355.413 ± 222.358 |
| lm_batch_likelihood_brackets_4_4d | **10.821 ± 0.231** | 16.188 ± 1.230 | 12.194 ± 0.428 | 18.880 ± 0.884 | 33.730 ± 25.279 |
| lm_batch_likelihood_sentence_3_12d | **17.369 ± 0.554** | 43.839 ± 1.094 | 30.039 ± 1.359 | 43.583 ± 4.362 | 60.107 ± 11.381 |
| lm_batch_likelihood_sentence_4_4d | 12.441 ± 0.583 | 17.165 ± 0.409 | **12.243 ± 0.291** | 18.718 ± 1.164 | 29.847 ± 15.775 |
| nary_matmul_chain_64 | **0.033 ± 0.001** | 0.040 ± 0.001 | 0.054 ± 0.005 | 0.103 ± 0.006 | 0.088 ± 0.051 |
| str_matrix_chain_multiplication_100 | **3.548 ± 0.098** | 5.075 ± 0.289 | 7.873 ± 0.278 | 11.338 ± 0.361 | 10.804 ± 1.417 |
| str_mps_varying_inner_product_200 | **9.791 ± 0.279** | 12.178 ± 0.340 | 17.742 ± 0.653 | 21.533 ± 0.865 | 22.259 ± 1.677 |
| str_nw_mera_closed_120 | **442.963 ± 17.992** | 496.385 ± 23.638 | 890.400 ± 24.102 | 887.802 ± 46.400 | 1011.626 ± 63.935 |
| str_nw_mera_open_26 | **435.267 ± 17.404** | 528.314 ± 15.549 | 546.051 ± 19.646 | 749.649 ± 34.592 | 1077.550 ± 52.358 |
| tensornetwork_permutation_focus_step409_316 | **155.367 ± 5.934** | 183.715 ± 7.029 | 313.432 ± 23.856 | 370.685 ± 13.452 | 465.730 ± 26.856 |
| tensornetwork_permutation_light_415 | 182.172 ± 5.090 | **132.001 ± 3.671** | 308.386 ± 14.276 | 367.542 ± 18.380 | 468.517 ± 44.479 |

##### Strategy: opt_size

Median ± IQR (ms). JULIA_NUM_THREADS=4, OMP_NUM_THREADS=4, RAYON_NUM_THREADS=4.

| Instance | tenferro-rs trace mode (ms) | tenferro-rs eager mode (ms) | PyTorch Python (ms) | JAX Python (XLA CPU dot) (ms) | OMEinsum.jl OpenBLAS (ms) |
|---|---:|---:|---:|---:|---:|
| bin_batched_matmul_b32_m128_n128_k128 | 0.888 ± 0.011 | **0.876 ± 0.010** | 1.888 ± 2.383 | 2.195 ± 0.478 | 7.384 ± 4.030 |
| bin_batched_matmul_b32_m64_n64_k64 | 0.152 ± 0.002 | **0.142 ± 0.001** | 0.282 ± 0.015 | 0.596 ± 0.030 | 0.521 ± 0.175 |
| bin_batched_outer_product_compact_j16_k16_o64_t64 | 0.305 ± 0.019 | 0.294 ± 0.013 | **0.084 ± 0.006** | 0.316 ± 0.020 | 0.639 ± 1.098 |
| bin_batched_outer_product_noncompact_j16_k16_o64_t64 | 0.254 ± 0.017 | 0.290 ± 0.012 | **0.085 ± 0.004** | 0.309 ± 0.026 | 5.131 ± 3.733 |
| bin_elementwise_mul_2048x2048 | **0.795 ± 0.056** | 0.810 ± 0.038 | 5.201 ± 0.380 | 9.015 ± 0.092 | 17.111 ± 4.421 |
| bin_elementwise_mul_512x512 | 0.074 ± 0.002 | 0.079 ± 0.005 | **0.067 ± 0.007** | 0.228 ± 0.028 | 0.104 ± 0.737 |
| bin_matmul_1024 | 14.264 ± 0.249 | **14.174 ± 0.332** | 33.753 ± 1.008 | 23.897 ± 0.460 | 38.594 ± 9.740 |
| bin_matmul_256 | 0.218 ± 0.008 | **0.211 ± 0.004** | 0.730 ± 0.008 | 0.572 ± 0.077 | 0.592 ± 0.023 |
| bin_omeinsum_batched_matmul_8x8_batch_4 | 0.010 ± 0.000 | **0.006 ± 0.000** | 0.027 ± 0.001 | 0.098 ± 0.019 | 0.011 ± 0.004 |
| bin_omeinsum_high_d_12x12_contract_4_batch_4 | 0.035 ± 0.001 | **0.033 ± 0.000** | 0.129 ± 0.014 | 0.174 ± 0.033 | 0.035 ± 0.002 |
| bin_omeinsum_matmul_10x10 | 0.023 ± 0.000 | 0.018 ± 0.000 | 0.026 ± 0.002 | 0.084 ± 0.015 | **0.017 ± 0.001** |
| bin_outer_product_4096 | 20.040 ± 0.488 | 20.157 ± 0.415 | **15.833 ± 0.502** | 27.271 ± 0.745 | 235.576 ± 37.694 |
| bin_permuted_r4_abcd_dbef_acef_d32 | 13.255 ± 0.086 | **12.915 ± 0.124** | 28.996 ± 0.522 | 25.866 ± 0.704 | 32.177 ± 8.652 |
| gm_queen5_5_3.wcsp | **840.709 ± 19.706** | 918.075 ± 33.434 | 1097.241 ± 31.341 | 1327.717 ± 65.912 | 2835.038 ± 64.212 |
| lm_batch_likelihood_brackets_4_4d | **11.260 ± 0.390** | 16.529 ± 0.456 | 12.640 ± 0.355 | 17.596 ± 0.766 | 23.299 ± 7.547 |
| lm_batch_likelihood_sentence_3_12d | **21.045 ± 1.090** | 50.437 ± 1.165 | 28.586 ± 1.403 | 47.250 ± 10.329 | 63.576 ± 48.277 |
| lm_batch_likelihood_sentence_4_4d | **10.847 ± 0.148** | 17.100 ± 0.961 | 13.551 ± 0.397 | 17.362 ± 1.071 | 29.651 ± 11.713 |
| nary_matmul_chain_64 | **0.033 ± 0.001** | 0.040 ± 0.001 | 0.054 ± 0.005 | 0.103 ± 0.006 | 0.088 ± 0.051 |
| str_matrix_chain_multiplication_100 | **3.819 ± 0.051** | 5.868 ± 0.390 | 7.870 ± 0.139 | 11.170 ± 0.396 | 10.737 ± 4.894 |
| str_mps_varying_inner_product_200 | **12.977 ± 0.447** | 16.234 ± 0.653 | 17.731 ± 0.355 | 21.448 ± 0.917 | 18.553 ± 1.435 |
| str_nw_mera_closed_120 | 495.801 ± 10.951 | **433.050 ± 56.484** | 697.507 ± 25.133 | 718.209 ± 34.072 | 782.407 ± 103.043 |
| str_nw_mera_open_26 | **443.024 ± 6.133** | 506.804 ± 11.604 | 537.100 ± 15.890 | 788.112 ± 34.978 | 1031.009 ± 43.740 |
| tensornetwork_permutation_focus_step409_316 | **155.367 ± 5.934** | 183.715 ± 7.029 | 313.432 ± 23.856 | 370.685 ± 13.452 | 465.730 ± 26.856 |
| tensornetwork_permutation_light_415 | 182.172 ± 5.090 | **132.001 ± 3.671** | 308.386 ± 14.276 | 367.542 ± 18.380 | 468.517 ± 44.479 |
