# CPU Einsum Benchmark Results

- Target profile: `amd-cpu`
- tenferro-rs commit: `d87a554ba64117525dd5c2415b373f8ebd09891c`
- Benchmark commit: `ee3d9b6c7084c54248c0a62d56776d7c11739e3f`

Generated from the explicit runs below; each section retains its own provenance and thread settings.

## Threads: 1

Source report: `data/results/amd-cpu/cpu/einsum/20261205_175142/report.md`.


- Suite: `cpu/einsum`
- Target profile: `amd-cpu`
- Suite file: `benchmarks/cpu/einsum.yaml`
- Run metadata: `data/results/amd-cpu/cpu/einsum/20261205_175142/run.yaml`
- Timestamp: `2026-12-05T17:51:42.149143+00:00`

Latest run: `./scripts/run_all.sh 1`.

This file is generated from one suite run under `data/results/amd-cpu/cpu/einsum/20261205_175142`.

- tenferro-rs commit: `d87a554ba64117525dd5c2415b373f8ebd09891c`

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

- `data/results/amd-cpu/cpu/einsum/20261205_175142/jax_cpu_t1_20261205_175142.log`
- `data/results/amd-cpu/cpu/einsum/20261205_175142/julia_omeinsum_t1_20261205_175142.log`
- `data/results/amd-cpu/cpu/einsum/20261205_175142/pytorch_cpu_t1_20261205_175142.log`
- `data/results/amd-cpu/cpu/einsum/20261205_175142/tenferro_eager_t1_20261205_175142.log`
- `data/results/amd-cpu/cpu/einsum/20261205_175142/tenferro_trace_t1_20261205_175142.log`

##### Strategy: opt_flops

Median ± IQR (ms). JULIA_NUM_THREADS=1, OMP_NUM_THREADS=1, RAYON_NUM_THREADS=1.

| Instance | tenferro-rs trace mode (ms) | tenferro-rs eager mode (ms) | PyTorch Python (ms) | JAX Python (XLA CPU dot) (ms) | OMEinsum.jl OpenBLAS (ms) |
|---|---:|---:|---:|---:|---:|
| bin_batched_matmul_b32_m128_n128_k128 | 1.529 ± 0.015 | **1.079 ± 0.002** | 2.717 ± 0.031 | 2.543 ± 0.040 | 5.353 ± 2.372 |
| bin_batched_matmul_b32_m64_n64_k64 | 0.225 ± 0.008 | **0.144 ± 0.001** | 0.394 ± 0.010 | 0.448 ± 0.042 | 0.883 ± 1.098 |
| bin_batched_outer_product_compact_j16_k16_o64_t64 | 0.451 ± 0.009 | 0.460 ± 0.008 | **0.085 ± 0.001** | 0.264 ± 0.029 | 2.381 ± 1.160 |
| bin_batched_outer_product_noncompact_j16_k16_o64_t64 | 1.246 ± 0.010 | 0.451 ± 0.009 | **0.086 ± 0.001** | 0.263 ± 0.017 | 3.587 ± 4.164 |
| bin_elementwise_mul_2048x2048 | 1.404 ± 0.060 | **1.275 ± 0.072** | 11.184 ± 0.080 | 13.673 ± 0.206 | 13.439 ± 4.723 |
| bin_elementwise_mul_512x512 | **0.052 ± 0.000** | 0.054 ± 0.011 | 0.071 ± 0.001 | 0.176 ± 0.024 | 0.081 ± 0.247 |
| bin_matmul_1024 | 26.673 ± 0.566 | **17.482 ± 0.691** | 41.162 ± 0.849 | 37.755 ± 0.362 | 35.877 ± 5.342 |
| bin_matmul_256 | 0.315 ± 0.007 | **0.265 ± 0.008** | 0.857 ± 0.004 | 0.683 ± 0.018 | 1.148 ± 0.631 |
| bin_omeinsum_batched_matmul_8x8_batch_4 | 0.006 ± 0.000 | **0.004 ± 0.000** | 0.014 ± 0.008 | 0.081 ± 0.011 | 0.007 ± 0.001 |
| bin_omeinsum_high_d_12x12_contract_4_batch_4 | **0.015 ± 0.000** | 0.016 ± 0.001 | 0.067 ± 0.001 | 0.130 ± 0.018 | 0.061 ± 0.017 |
| bin_omeinsum_matmul_10x10 | 0.009 ± 0.000 | **0.005 ± 0.000** | 0.014 ± 0.001 | 0.051 ± 0.008 | 0.014 ± 0.001 |
| bin_outer_product_4096 | 44.705 ± 1.424 | 45.141 ± 0.544 | **39.150 ± 0.380** | 40.585 ± 1.320 | 248.962 ± 159.506 |
| bin_permuted_r4_abcd_dbef_acef_d32 | 19.322 ± 0.445 | **18.033 ± 0.205** | 41.623 ± 0.583 | 38.708 ± 0.428 | 30.891 ± 4.497 |
| gm_queen5_5_3.wcsp | 4688.111 ± 181.197 | **4276.217 ± 133.957** | 4925.671 ± 573.692 | 4291.251 ± 105.116 | 7378.763 ± 132.273 |
| lm_batch_likelihood_brackets_4_4d | 13.604 ± 1.195 | 18.056 ± 0.387 | 17.768 ± 0.640 | **8.473 ± 0.157** | 16.557 ± 12.931 |
| lm_batch_likelihood_sentence_3_12d | **25.683 ± 0.984** | 70.667 ± 1.694 | 85.834 ± 5.737 | 64.437 ± 1.115 | 41.580 ± 5.448 |
| lm_batch_likelihood_sentence_4_4d | 14.843 ± 1.165 | 19.857 ± 0.546 | 22.235 ± 0.439 | **9.521 ± 0.229** | 16.576 ± 7.256 |
| nary_matmul_chain_64 | 0.016 ± 0.001 | **0.013 ± 0.000** | 0.037 ± 0.012 | 0.077 ± 0.005 | 0.168 ± 0.118 |
| str_matrix_chain_multiplication_100 | **4.514 ± 0.154** | 4.944 ± 0.082 | 11.350 ± 0.161 | 9.476 ± 0.301 | 11.183 ± 1.580 |
| str_mps_varying_inner_product_200 | **6.969 ± 0.712** | 9.450 ± 0.217 | 17.135 ± 0.313 | 14.660 ± 0.228 | 17.712 ± 3.107 |
| str_nw_mera_closed_120 | **625.842 ± 12.163** | 646.808 ± 10.615 | 1460.140 ± 92.474 | 1517.284 ± 38.164 | 1143.878 ± 24.699 |
| str_nw_mera_open_26 | **533.923 ± 13.350** | 779.746 ± 16.625 | 909.242 ± 35.733 | 1255.700 ± 14.837 | 1146.036 ± 35.747 |
| tensornetwork_permutation_focus_step409_316 | **193.169 ± 3.930** | 283.109 ± 8.892 | 615.850 ± 15.693 | 1067.809 ± 354.182 | 408.638 ± 32.988 |
| tensornetwork_permutation_light_415 | **186.328 ± 3.119** | 219.840 ± 3.561 | 599.456 ± 2.686 | 974.448 ± 325.628 | 412.516 ± 28.400 |

##### Strategy: opt_size

Median ± IQR (ms). JULIA_NUM_THREADS=1, OMP_NUM_THREADS=1, RAYON_NUM_THREADS=1.

| Instance | tenferro-rs trace mode (ms) | tenferro-rs eager mode (ms) | PyTorch Python (ms) | JAX Python (XLA CPU dot) (ms) | OMEinsum.jl OpenBLAS (ms) |
|---|---:|---:|---:|---:|---:|
| bin_batched_matmul_b32_m128_n128_k128 | 1.529 ± 0.015 | **1.079 ± 0.002** | 2.717 ± 0.031 | 2.543 ± 0.040 | 5.353 ± 2.372 |
| bin_batched_matmul_b32_m64_n64_k64 | 0.225 ± 0.008 | **0.144 ± 0.001** | 0.394 ± 0.010 | 0.448 ± 0.042 | 0.883 ± 1.098 |
| bin_batched_outer_product_compact_j16_k16_o64_t64 | 0.451 ± 0.009 | 0.460 ± 0.008 | **0.085 ± 0.001** | 0.264 ± 0.029 | 2.381 ± 1.160 |
| bin_batched_outer_product_noncompact_j16_k16_o64_t64 | 1.246 ± 0.010 | 0.451 ± 0.009 | **0.086 ± 0.001** | 0.263 ± 0.017 | 3.587 ± 4.164 |
| bin_elementwise_mul_2048x2048 | 1.404 ± 0.060 | **1.275 ± 0.072** | 11.184 ± 0.080 | 13.673 ± 0.206 | 13.439 ± 4.723 |
| bin_elementwise_mul_512x512 | **0.052 ± 0.000** | 0.054 ± 0.011 | 0.071 ± 0.001 | 0.176 ± 0.024 | 0.081 ± 0.247 |
| bin_matmul_1024 | 26.673 ± 0.566 | **17.482 ± 0.691** | 41.162 ± 0.849 | 37.755 ± 0.362 | 35.877 ± 5.342 |
| bin_matmul_256 | 0.315 ± 0.007 | **0.265 ± 0.008** | 0.857 ± 0.004 | 0.683 ± 0.018 | 1.148 ± 0.631 |
| bin_omeinsum_batched_matmul_8x8_batch_4 | 0.006 ± 0.000 | **0.004 ± 0.000** | 0.014 ± 0.008 | 0.081 ± 0.011 | 0.007 ± 0.001 |
| bin_omeinsum_high_d_12x12_contract_4_batch_4 | **0.015 ± 0.000** | 0.016 ± 0.001 | 0.067 ± 0.001 | 0.130 ± 0.018 | 0.061 ± 0.017 |
| bin_omeinsum_matmul_10x10 | 0.009 ± 0.000 | **0.005 ± 0.000** | 0.014 ± 0.001 | 0.051 ± 0.008 | 0.014 ± 0.001 |
| bin_outer_product_4096 | 44.705 ± 1.424 | 45.141 ± 0.544 | **39.150 ± 0.380** | 40.585 ± 1.320 | 248.962 ± 159.506 |
| bin_permuted_r4_abcd_dbef_acef_d32 | 19.322 ± 0.445 | **18.033 ± 0.205** | 41.623 ± 0.583 | 38.708 ± 0.428 | 30.891 ± 4.497 |
| gm_queen5_5_3.wcsp | **1267.803 ± 15.510** | 1513.284 ± 14.368 | 1931.551 ± 112.748 | 1588.089 ± 33.393 | 2465.694 ± 69.731 |
| lm_batch_likelihood_brackets_4_4d | 13.841 ± 0.709 | 17.278 ± 0.413 | 18.521 ± 0.996 | **11.591 ± 0.179** | 16.151 ± 12.288 |
| lm_batch_likelihood_sentence_3_12d | **32.322 ± 0.988** | 72.159 ± 1.609 | 43.650 ± 0.534 | 65.328 ± 0.417 | 59.742 ± 61.241 |
| lm_batch_likelihood_sentence_4_4d | 12.962 ± 0.558 | 18.861 ± 0.839 | 20.219 ± 0.358 | **9.288 ± 0.190** | 15.659 ± 37.214 |
| nary_matmul_chain_64 | 0.016 ± 0.001 | **0.013 ± 0.000** | 0.037 ± 0.012 | 0.077 ± 0.005 | 0.168 ± 0.118 |
| str_matrix_chain_multiplication_100 | **4.369 ± 0.039** | 5.073 ± 0.067 | 10.519 ± 0.127 | 9.304 ± 0.070 | 10.576 ± 1.297 |
| str_mps_varying_inner_product_200 | **8.685 ± 0.098** | 10.028 ± 0.235 | 13.295 ± 0.139 | 13.627 ± 0.281 | 15.493 ± 1.180 |
| str_nw_mera_closed_120 | 593.111 ± 12.558 | **553.007 ± 22.815** | 1146.027 ± 20.947 | 1185.999 ± 43.446 | 916.239 ± 44.431 |
| str_nw_mera_open_26 | **554.146 ± 13.211** | 796.497 ± 15.851 | 919.936 ± 15.277 | 1316.899 ± 49.758 | 1097.581 ± 36.756 |
| tensornetwork_permutation_focus_step409_316 | **193.169 ± 3.930** | 283.109 ± 8.892 | 615.850 ± 15.693 | 1067.809 ± 354.182 | 408.638 ± 32.988 |
| tensornetwork_permutation_light_415 | **186.328 ± 3.119** | 219.840 ± 3.561 | 599.456 ± 2.686 | 974.448 ± 325.628 | 412.516 ± 28.400 |

## Threads: 4

Source report: `data/results/amd-cpu/cpu/einsum/20261205_181946/report.md`.


- Suite: `cpu/einsum`
- Target profile: `amd-cpu`
- Suite file: `benchmarks/cpu/einsum.yaml`
- Run metadata: `data/results/amd-cpu/cpu/einsum/20261205_181946/run.yaml`
- Timestamp: `2026-12-05T18:19:46.434494+00:00`

Latest run: `./scripts/run_all.sh 4`.

This file is generated from one suite run under `data/results/amd-cpu/cpu/einsum/20261205_181946`.

- tenferro-rs commit: `d87a554ba64117525dd5c2415b373f8ebd09891c`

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

- `data/results/amd-cpu/cpu/einsum/20261205_181946/jax_cpu_t4_20261205_181946.log`
- `data/results/amd-cpu/cpu/einsum/20261205_181946/julia_omeinsum_t4_20261205_181946.log`
- `data/results/amd-cpu/cpu/einsum/20261205_181946/pytorch_cpu_t4_20261205_181946.log`
- `data/results/amd-cpu/cpu/einsum/20261205_181946/tenferro_eager_t4_20261205_181946.log`
- `data/results/amd-cpu/cpu/einsum/20261205_181946/tenferro_trace_t4_20261205_181946.log`

##### Strategy: opt_flops

Median ± IQR (ms). JULIA_NUM_THREADS=4, OMP_NUM_THREADS=4, RAYON_NUM_THREADS=4.

| Instance | tenferro-rs trace mode (ms) | tenferro-rs eager mode (ms) | PyTorch Python (ms) | JAX Python (XLA CPU dot) (ms) | OMEinsum.jl OpenBLAS (ms) |
|---|---:|---:|---:|---:|---:|
| bin_batched_matmul_b32_m128_n128_k128 | 0.915 ± 0.004 | **0.671 ± 0.005** | 1.337 ± 0.373 | 1.418 ± 0.391 | 8.909 ± 3.371 |
| bin_batched_matmul_b32_m64_n64_k64 | 0.197 ± 0.004 | **0.144 ± 0.003** | 0.214 ± 0.016 | 0.420 ± 0.019 | 0.329 ± 0.265 |
| bin_batched_outer_product_compact_j16_k16_o64_t64 | 0.207 ± 0.002 | 0.201 ± 0.001 | **0.057 ± 0.001** | 0.193 ± 0.017 | 2.319 ± 1.526 |
| bin_batched_outer_product_noncompact_j16_k16_o64_t64 | 0.176 ± 0.001 | 0.199 ± 0.008 | **0.058 ± 0.002** | 0.187 ± 0.016 | 3.429 ± 2.413 |
| bin_elementwise_mul_2048x2048 | 0.549 ± 0.022 | **0.515 ± 0.019** | 4.018 ± 0.147 | 6.930 ± 0.399 | 13.018 ± 0.533 |
| bin_elementwise_mul_512x512 | 0.048 ± 0.000 | **0.043 ± 0.001** | 0.047 ± 0.000 | 0.146 ± 0.021 | 0.081 ± 0.560 |
| bin_matmul_1024 | 12.275 ± 0.297 | **9.736 ± 0.251** | 24.362 ± 0.524 | 17.255 ± 0.168 | 28.839 ± 7.506 |
| bin_matmul_256 | 0.195 ± 0.006 | **0.157 ± 0.004** | 0.563 ± 0.013 | 0.393 ± 0.036 | 0.455 ± 0.021 |
| bin_omeinsum_batched_matmul_8x8_batch_4 | 0.008 ± 0.000 | **0.006 ± 0.000** | 0.021 ± 0.001 | 0.080 ± 0.012 | 0.008 ± 0.001 |
| bin_omeinsum_high_d_12x12_contract_4_batch_4 | **0.025 ± 0.001** | 0.027 ± 0.001 | 0.101 ± 0.003 | 0.119 ± 0.024 | 0.031 ± 0.006 |
| bin_omeinsum_matmul_10x10 | 0.020 ± 0.001 | 0.015 ± 0.001 | 0.020 ± 0.000 | 0.048 ± 0.008 | **0.014 ± 0.001** |
| bin_outer_product_4096 | 13.651 ± 0.508 | 13.440 ± 0.568 | **12.146 ± 0.408** | 19.882 ± 0.626 | 203.187 ± 29.483 |
| bin_permuted_r4_abcd_dbef_acef_d32 | 9.140 ± 0.070 | **8.730 ± 0.103** | 21.233 ± 0.325 | 20.648 ± 3.444 | 23.623 ± 9.740 |
| gm_queen5_5_3.wcsp | 2241.362 ± 52.642 | 2403.979 ± 45.507 | **2143.497 ± 23.231** | 2648.397 ± 50.412 | 6888.172 ± 117.793 |
| lm_batch_likelihood_brackets_4_4d | **6.842 ± 0.073** | 11.754 ± 1.896 | 8.579 ± 0.164 | 13.080 ± 1.032 | 25.204 ± 15.472 |
| lm_batch_likelihood_sentence_3_12d | **11.592 ± 0.191** | 23.000 ± 10.338 | 39.568 ± 1.567 | 33.103 ± 6.537 | 43.771 ± 9.362 |
| lm_batch_likelihood_sentence_4_4d | **7.638 ± 0.049** | 11.992 ± 0.157 | 8.945 ± 0.168 | 13.400 ± 1.766 | 25.691 ± 12.967 |
| nary_matmul_chain_64 | **0.027 ± 0.001** | 0.031 ± 0.001 | 0.041 ± 0.006 | 0.070 ± 0.003 | 0.039 ± 0.020 |
| str_matrix_chain_multiplication_100 | **2.881 ± 0.053** | 4.310 ± 0.058 | 5.955 ± 0.083 | 8.867 ± 0.312 | 9.120 ± 6.558 |
| str_mps_varying_inner_product_200 | **5.770 ± 0.080** | 9.763 ± 0.457 | 13.020 ± 0.626 | 16.511 ± 0.261 | 17.622 ± 1.430 |
| str_nw_mera_closed_120 | **303.208 ± 10.345** | 345.540 ± 15.703 | 672.485 ± 20.102 | 688.505 ± 25.912 | 788.624 ± 42.365 |
| str_nw_mera_open_26 | **296.769 ± 15.061** | 375.805 ± 15.403 | 431.003 ± 21.122 | 593.523 ± 23.120 | 899.600 ± 44.451 |
| tensornetwork_permutation_focus_step409_316 | **109.328 ± 2.294** | 127.069 ± 2.267 | 241.005 ± 15.247 | 287.716 ± 18.963 | 377.243 ± 27.166 |
| tensornetwork_permutation_light_415 | 125.013 ± 3.544 | **94.628 ± 3.227** | 242.029 ± 7.674 | 303.659 ± 24.148 | 359.671 ± 27.349 |

##### Strategy: opt_size

Median ± IQR (ms). JULIA_NUM_THREADS=4, OMP_NUM_THREADS=4, RAYON_NUM_THREADS=4.

| Instance | tenferro-rs trace mode (ms) | tenferro-rs eager mode (ms) | PyTorch Python (ms) | JAX Python (XLA CPU dot) (ms) | OMEinsum.jl OpenBLAS (ms) |
|---|---:|---:|---:|---:|---:|
| bin_batched_matmul_b32_m128_n128_k128 | 0.915 ± 0.004 | **0.671 ± 0.005** | 1.337 ± 0.373 | 1.418 ± 0.391 | 8.909 ± 3.371 |
| bin_batched_matmul_b32_m64_n64_k64 | 0.197 ± 0.004 | **0.144 ± 0.003** | 0.214 ± 0.016 | 0.420 ± 0.019 | 0.329 ± 0.265 |
| bin_batched_outer_product_compact_j16_k16_o64_t64 | 0.207 ± 0.002 | 0.201 ± 0.001 | **0.057 ± 0.001** | 0.193 ± 0.017 | 2.319 ± 1.526 |
| bin_batched_outer_product_noncompact_j16_k16_o64_t64 | 0.176 ± 0.001 | 0.199 ± 0.008 | **0.058 ± 0.002** | 0.187 ± 0.016 | 3.429 ± 2.413 |
| bin_elementwise_mul_2048x2048 | 0.549 ± 0.022 | **0.515 ± 0.019** | 4.018 ± 0.147 | 6.930 ± 0.399 | 13.018 ± 0.533 |
| bin_elementwise_mul_512x512 | 0.048 ± 0.000 | **0.043 ± 0.001** | 0.047 ± 0.000 | 0.146 ± 0.021 | 0.081 ± 0.560 |
| bin_matmul_1024 | 12.275 ± 0.297 | **9.736 ± 0.251** | 24.362 ± 0.524 | 17.255 ± 0.168 | 28.839 ± 7.506 |
| bin_matmul_256 | 0.195 ± 0.006 | **0.157 ± 0.004** | 0.563 ± 0.013 | 0.393 ± 0.036 | 0.455 ± 0.021 |
| bin_omeinsum_batched_matmul_8x8_batch_4 | 0.008 ± 0.000 | **0.006 ± 0.000** | 0.021 ± 0.001 | 0.080 ± 0.012 | 0.008 ± 0.001 |
| bin_omeinsum_high_d_12x12_contract_4_batch_4 | **0.025 ± 0.001** | 0.027 ± 0.001 | 0.101 ± 0.003 | 0.119 ± 0.024 | 0.031 ± 0.006 |
| bin_omeinsum_matmul_10x10 | 0.020 ± 0.001 | 0.015 ± 0.001 | 0.020 ± 0.000 | 0.048 ± 0.008 | **0.014 ± 0.001** |
| bin_outer_product_4096 | 13.651 ± 0.508 | 13.440 ± 0.568 | **12.146 ± 0.408** | 19.882 ± 0.626 | 203.187 ± 29.483 |
| bin_permuted_r4_abcd_dbef_acef_d32 | 9.140 ± 0.070 | **8.730 ± 0.103** | 21.233 ± 0.325 | 20.648 ± 3.444 | 23.623 ± 9.740 |
| gm_queen5_5_3.wcsp | **588.733 ± 20.179** | 656.286 ± 21.663 | 866.989 ± 19.728 | 1050.407 ± 37.012 | 2345.421 ± 43.505 |
| lm_batch_likelihood_brackets_4_4d | **7.558 ± 0.256** | 10.723 ± 0.112 | 8.638 ± 0.232 | 12.813 ± 0.421 | 21.858 ± 3.505 |
| lm_batch_likelihood_sentence_3_12d | **14.139 ± 0.332** | 34.611 ± 2.243 | 21.166 ± 0.496 | 40.547 ± 6.433 | 56.739 ± 34.475 |
| lm_batch_likelihood_sentence_4_4d | **7.166 ± 0.146** | 11.762 ± 0.174 | 9.558 ± 0.142 | 14.279 ± 2.456 | 24.512 ± 6.418 |
| nary_matmul_chain_64 | **0.027 ± 0.001** | 0.031 ± 0.001 | 0.041 ± 0.006 | 0.070 ± 0.003 | 0.039 ± 0.020 |
| str_matrix_chain_multiplication_100 | **3.405 ± 0.067** | 4.657 ± 0.133 | 6.069 ± 0.269 | 8.682 ± 0.486 | 8.713 ± 1.076 |
| str_mps_varying_inner_product_200 | **9.071 ± 0.673** | 11.182 ± 0.183 | 12.702 ± 0.151 | 16.191 ± 2.026 | 19.421 ± 10.902 |
| str_nw_mera_closed_120 | 337.278 ± 14.771 | **309.201 ± 9.816** | 528.359 ± 22.039 | 541.490 ± 22.794 | 651.717 ± 55.334 |
| str_nw_mera_open_26 | **300.411 ± 9.962** | 378.568 ± 13.904 | 419.845 ± 12.151 | 599.640 ± 25.626 | 861.682 ± 22.573 |
| tensornetwork_permutation_focus_step409_316 | **109.328 ± 2.294** | 127.069 ± 2.267 | 241.005 ± 15.247 | 287.716 ± 18.963 | 377.243 ± 27.166 |
| tensornetwork_permutation_light_415 | 125.013 ± 3.544 | **94.628 ± 3.227** | 242.029 ± 7.674 | 303.659 ± 24.148 | 359.671 ± 27.349 |
