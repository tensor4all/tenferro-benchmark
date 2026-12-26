# CPU Einsum Benchmark Results

- Target profile: `amd-cpu`
- tenferro-rs commit: `4a9a7fdca885c1717fdf5a7c7c6246920e796dcd`
- Benchmark commit: `5111742804401c349312bcda4803c814560ea14e`

Generated from the explicit runs below; each section retains its own provenance and thread settings.

## Threads: 1

Source report: `data/results/amd-cpu/cpu/einsum/20261226_175248/report.md`.


- Suite: `cpu/einsum`
- Target profile: `amd-cpu`
- Suite file: `benchmarks/cpu/einsum.yaml`
- Run metadata: `data/results/amd-cpu/cpu/einsum/20261226_175248/run.yaml`
- Timestamp: `2026-12-26T17:52:48.699092+00:00`

Latest run: `./scripts/run_all.sh 1`.

This file is generated from one suite run under `data/results/amd-cpu/cpu/einsum/20261226_175248`.

- tenferro-rs commit: `4a9a7fdca885c1717fdf5a7c7c6246920e796dcd`

### CPU Information

- Model: `AMD EPYC 9V74 80-Core Processor`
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

- `data/results/amd-cpu/cpu/einsum/20261226_175248/jax_cpu_t1_20261226_175248.log`
- `data/results/amd-cpu/cpu/einsum/20261226_175248/julia_omeinsum_t1_20261226_175248.log`
- `data/results/amd-cpu/cpu/einsum/20261226_175248/pytorch_cpu_t1_20261226_175248.log`
- `data/results/amd-cpu/cpu/einsum/20261226_175248/tenferro_eager_t1_20261226_175248.log`
- `data/results/amd-cpu/cpu/einsum/20261226_175248/tenferro_trace_t1_20261226_175248.log`

##### Strategy: opt_flops

Median ± IQR (ms). JULIA_NUM_THREADS=1, OMP_NUM_THREADS=1, RAYON_NUM_THREADS=1.

| Instance | tenferro-rs trace mode (ms) | tenferro-rs eager mode (ms) | PyTorch Python (ms) | JAX Python (XLA CPU dot) (ms) | OMEinsum.jl OpenBLAS (ms) |
|---|---:|---:|---:|---:|---:|
| bin_batched_matmul_b32_m128_n128_k128 | **2.701 ± 0.031** | 2.705 ± 0.029 | 4.775 ± 0.099 | 4.193 ± 0.223 | 9.142 ± 3.674 |
| bin_batched_matmul_b32_m64_n64_k64 | **0.331 ± 0.025** | 0.333 ± 0.016 | 0.556 ± 0.018 | 0.632 ± 0.070 | 0.603 ± 0.219 |
| bin_batched_outer_product_compact_j16_k16_o64_t64 | 0.514 ± 0.021 | 0.546 ± 0.011 | **0.130 ± 0.012** | 0.483 ± 0.060 | 1.031 ± 2.349 |
| bin_batched_outer_product_noncompact_j16_k16_o64_t64 | 0.794 ± 0.008 | 0.515 ± 0.013 | **0.128 ± 0.017** | 0.483 ± 0.059 | 6.076 ± 5.435 |
| bin_elementwise_mul_2048x2048 | **2.278 ± 0.140** | 2.883 ± 0.114 | 15.089 ± 0.214 | 16.759 ± 1.154 | 16.575 ± 4.322 |
| bin_elementwise_mul_512x512 | 0.075 ± 0.002 | **0.069 ± 0.000** | 0.086 ± 0.022 | 0.251 ± 0.045 | 0.124 ± 0.791 |
| bin_matmul_1024 | **39.586 ± 0.358** | 40.301 ± 0.148 | 54.690 ± 0.291 | 49.457 ± 0.229 | 66.523 ± 5.256 |
| bin_matmul_256 | 0.601 ± 0.010 | **0.597 ± 0.012** | 1.263 ± 0.062 | 0.913 ± 0.041 | 1.101 ± 0.010 |
| bin_omeinsum_batched_matmul_8x8_batch_4 | 0.008 ± 0.000 | **0.004 ± 0.000** | 0.021 ± 0.006 | 0.129 ± 0.025 | 0.011 ± 0.001 |
| bin_omeinsum_high_d_12x12_contract_4_batch_4 | 0.021 ± 0.001 | **0.020 ± 0.000** | 0.095 ± 0.006 | 0.215 ± 0.046 | 0.068 ± 0.018 |
| bin_omeinsum_matmul_10x10 | 0.009 ± 0.000 | **0.007 ± 0.000** | 0.019 ± 0.001 | 0.102 ± 0.019 | 0.019 ± 0.001 |
| bin_outer_product_4096 | 53.470 ± 1.093 | 54.687 ± 1.040 | **46.483 ± 0.260** | 50.783 ± 0.304 | 261.182 ± 40.867 |
| bin_permuted_r4_abcd_dbef_acef_d32 | **40.647 ± 0.982** | 43.612 ± 0.215 | 56.690 ± 0.208 | 52.136 ± 0.463 | 55.516 ± 11.699 |
| gm_queen5_5_3.wcsp | 6811.477 ± 343.088 | **5200.660 ± 43.185** | 6013.184 ± 239.995 | 6270.985 ± 188.946 | 8158.517 ± 147.135 |
| lm_batch_likelihood_brackets_4_4d | 23.818 ± 0.573 | 29.556 ± 1.235 | 31.005 ± 1.517 | **16.367 ± 1.251** | 33.502 ± 25.614 |
| lm_batch_likelihood_sentence_3_12d | **52.337 ± 1.648** | 118.017 ± 2.315 | 101.805 ± 0.964 | 89.091 ± 2.635 | 67.103 ± 5.167 |
| lm_batch_likelihood_sentence_4_4d | 24.159 ± 0.729 | 34.633 ± 0.608 | 30.235 ± 1.195 | **15.567 ± 1.445** | 22.567 ± 0.774 |
| nary_matmul_chain_64 | **0.029 ± 0.001** | **0.029 ± 0.004** | 0.050 ± 0.001 | 0.121 ± 0.010 | 0.064 ± 0.035 |
| str_matrix_chain_multiplication_100 | **9.348 ± 0.065** | 11.008 ± 0.205 | 15.968 ± 0.304 | 13.935 ± 0.276 | 15.148 ± 0.229 |
| str_mps_varying_inner_product_200 | **11.926 ± 0.108** | 14.383 ± 0.228 | 22.494 ± 0.145 | 21.068 ± 0.166 | 23.777 ± 1.447 |
| str_nw_mera_closed_120 | **1249.562 ± 14.840** | 1308.141 ± 17.103 | 1852.934 ± 24.325 | 1933.199 ± 18.441 | 1703.798 ± 55.452 |
| str_nw_mera_open_26 | **963.847 ± 6.825** | 1349.630 ± 19.531 | 1138.495 ± 57.970 | 1583.791 ± 21.967 | 1508.377 ± 29.848 |
| tensornetwork_permutation_focus_step409_316 | **278.323 ± 3.430** | 399.663 ± 6.934 | 796.609 ± 12.704 | 895.848 ± 127.235 | 483.724 ± 87.383 |
| tensornetwork_permutation_light_415 | **279.160 ± 4.756** | 323.256 ± 4.766 | 761.953 ± 11.468 | 777.826 ± 50.050 | 482.815 ± 33.321 |

##### Strategy: opt_size

Median ± IQR (ms). JULIA_NUM_THREADS=1, OMP_NUM_THREADS=1, RAYON_NUM_THREADS=1.

| Instance | tenferro-rs trace mode (ms) | tenferro-rs eager mode (ms) | PyTorch Python (ms) | JAX Python (XLA CPU dot) (ms) | OMEinsum.jl OpenBLAS (ms) |
|---|---:|---:|---:|---:|---:|
| bin_batched_matmul_b32_m128_n128_k128 | **2.701 ± 0.031** | 2.705 ± 0.029 | 4.775 ± 0.099 | 4.193 ± 0.223 | 9.142 ± 3.674 |
| bin_batched_matmul_b32_m64_n64_k64 | **0.331 ± 0.025** | 0.333 ± 0.016 | 0.556 ± 0.018 | 0.632 ± 0.070 | 0.603 ± 0.219 |
| bin_batched_outer_product_compact_j16_k16_o64_t64 | 0.514 ± 0.021 | 0.546 ± 0.011 | **0.130 ± 0.012** | 0.483 ± 0.060 | 1.031 ± 2.349 |
| bin_batched_outer_product_noncompact_j16_k16_o64_t64 | 0.794 ± 0.008 | 0.515 ± 0.013 | **0.128 ± 0.017** | 0.483 ± 0.059 | 6.076 ± 5.435 |
| bin_elementwise_mul_2048x2048 | **2.278 ± 0.140** | 2.883 ± 0.114 | 15.089 ± 0.214 | 16.759 ± 1.154 | 16.575 ± 4.322 |
| bin_elementwise_mul_512x512 | 0.075 ± 0.002 | **0.069 ± 0.000** | 0.086 ± 0.022 | 0.251 ± 0.045 | 0.124 ± 0.791 |
| bin_matmul_1024 | **39.586 ± 0.358** | 40.301 ± 0.148 | 54.690 ± 0.291 | 49.457 ± 0.229 | 66.523 ± 5.256 |
| bin_matmul_256 | 0.601 ± 0.010 | **0.597 ± 0.012** | 1.263 ± 0.062 | 0.913 ± 0.041 | 1.101 ± 0.010 |
| bin_omeinsum_batched_matmul_8x8_batch_4 | 0.008 ± 0.000 | **0.004 ± 0.000** | 0.021 ± 0.006 | 0.129 ± 0.025 | 0.011 ± 0.001 |
| bin_omeinsum_high_d_12x12_contract_4_batch_4 | 0.021 ± 0.001 | **0.020 ± 0.000** | 0.095 ± 0.006 | 0.215 ± 0.046 | 0.068 ± 0.018 |
| bin_omeinsum_matmul_10x10 | 0.009 ± 0.000 | **0.007 ± 0.000** | 0.019 ± 0.001 | 0.102 ± 0.019 | 0.019 ± 0.001 |
| bin_outer_product_4096 | 53.470 ± 1.093 | 54.687 ± 1.040 | **46.483 ± 0.260** | 50.783 ± 0.304 | 261.182 ± 40.867 |
| bin_permuted_r4_abcd_dbef_acef_d32 | **40.647 ± 0.982** | 43.612 ± 0.215 | 56.690 ± 0.208 | 52.136 ± 0.463 | 55.516 ± 11.699 |
| gm_queen5_5_3.wcsp | **2044.915 ± 40.432** | 2106.101 ± 86.186 | 2777.987 ± 64.683 | 2326.905 ± 30.841 | 2885.045 ± 94.681 |
| lm_batch_likelihood_brackets_4_4d | 25.751 ± 0.917 | 26.847 ± 1.258 | 30.329 ± 0.531 | **14.672 ± 0.827** | 23.576 ± 23.432 |
| lm_batch_likelihood_sentence_3_12d | **53.187 ± 1.807** | 104.080 ± 2.964 | 74.257 ± 2.844 | 112.416 ± 2.153 | 73.104 ± 33.528 |
| lm_batch_likelihood_sentence_4_4d | 26.088 ± 3.330 | 32.392 ± 0.788 | 31.675 ± 0.689 | **13.812 ± 0.499** | 22.970 ± 10.198 |
| nary_matmul_chain_64 | **0.029 ± 0.001** | **0.029 ± 0.004** | 0.050 ± 0.001 | 0.121 ± 0.010 | 0.064 ± 0.035 |
| str_matrix_chain_multiplication_100 | **9.002 ± 0.333** | 12.268 ± 0.099 | 16.227 ± 0.124 | 13.591 ± 0.110 | 15.457 ± 0.732 |
| str_mps_varying_inner_product_200 | **12.714 ± 0.419** | 14.814 ± 0.170 | 21.259 ± 0.471 | 25.100 ± 0.203 | 21.657 ± 11.587 |
| str_nw_mera_closed_120 | 1226.183 ± 10.324 | **1195.288 ± 39.669** | 1414.702 ± 19.530 | 1570.932 ± 40.006 | 1367.752 ± 30.198 |
| str_nw_mera_open_26 | **973.833 ± 11.584** | 1372.477 ± 54.177 | 1130.334 ± 18.328 | 1697.606 ± 76.135 | 1452.594 ± 57.551 |
| tensornetwork_permutation_focus_step409_316 | **278.323 ± 3.430** | 399.663 ± 6.934 | 796.609 ± 12.704 | 895.848 ± 127.235 | 483.724 ± 87.383 |
| tensornetwork_permutation_light_415 | **279.160 ± 4.756** | 323.256 ± 4.766 | 761.953 ± 11.468 | 777.826 ± 50.050 | 482.815 ± 33.321 |

## Threads: 4

Source report: `data/results/amd-cpu/cpu/einsum/20261226_183015/report.md`.


- Suite: `cpu/einsum`
- Target profile: `amd-cpu`
- Suite file: `benchmarks/cpu/einsum.yaml`
- Run metadata: `data/results/amd-cpu/cpu/einsum/20261226_183015/run.yaml`
- Timestamp: `2026-12-26T18:30:15.059464+00:00`

Latest run: `./scripts/run_all.sh 4`.

This file is generated from one suite run under `data/results/amd-cpu/cpu/einsum/20261226_183015`.

- tenferro-rs commit: `4a9a7fdca885c1717fdf5a7c7c6246920e796dcd`

### CPU Information

- Model: `AMD EPYC 9V74 80-Core Processor`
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

- `data/results/amd-cpu/cpu/einsum/20261226_183015/jax_cpu_t4_20261226_183015.log`
- `data/results/amd-cpu/cpu/einsum/20261226_183015/julia_omeinsum_t4_20261226_183015.log`
- `data/results/amd-cpu/cpu/einsum/20261226_183015/pytorch_cpu_t4_20261226_183015.log`
- `data/results/amd-cpu/cpu/einsum/20261226_183015/tenferro_eager_t4_20261226_183015.log`
- `data/results/amd-cpu/cpu/einsum/20261226_183015/tenferro_trace_t4_20261226_183015.log`

##### Strategy: opt_flops

Median ± IQR (ms). JULIA_NUM_THREADS=4, OMP_NUM_THREADS=4, RAYON_NUM_THREADS=4.

| Instance | tenferro-rs trace mode (ms) | tenferro-rs eager mode (ms) | PyTorch Python (ms) | JAX Python (XLA CPU dot) (ms) | OMEinsum.jl OpenBLAS (ms) |
|---|---:|---:|---:|---:|---:|
| bin_batched_matmul_b32_m128_n128_k128 | 1.273 ± 0.011 | **1.269 ± 0.011** | 1.858 ± 1.176 | 2.604 ± 0.645 | 9.802 ± 2.183 |
| bin_batched_matmul_b32_m64_n64_k64 | 0.206 ± 0.032 | **0.201 ± 0.002** | 0.293 ± 0.014 | 0.571 ± 0.019 | 0.625 ± 0.971 |
| bin_batched_outer_product_compact_j16_k16_o64_t64 | 0.324 ± 0.011 | 0.327 ± 0.010 | **0.077 ± 0.002** | 0.343 ± 0.021 | 1.673 ± 2.242 |
| bin_batched_outer_product_noncompact_j16_k16_o64_t64 | 0.253 ± 0.010 | 0.325 ± 0.012 | **0.078 ± 0.004** | 0.344 ± 0.022 | 5.234 ± 3.372 |
| bin_elementwise_mul_2048x2048 | **0.870 ± 0.054** | 0.891 ± 0.034 | 5.495 ± 0.369 | 9.184 ± 0.552 | 16.238 ± 0.337 |
| bin_elementwise_mul_512x512 | 0.060 ± 0.005 | **0.054 ± 0.004** | 0.058 ± 0.004 | 0.227 ± 0.014 | 0.111 ± 0.855 |
| bin_matmul_1024 | 19.034 ± 0.062 | **18.947 ± 0.038** | 31.165 ± 0.421 | 26.475 ± 1.019 | 39.319 ± 6.564 |
| bin_matmul_256 | 0.316 ± 0.011 | **0.309 ± 0.010** | 0.818 ± 0.005 | 0.585 ± 0.058 | 1.418 ± 0.700 |
| bin_omeinsum_batched_matmul_8x8_batch_4 | 0.011 ± 0.000 | **0.007 ± 0.000** | 0.028 ± 0.004 | 0.123 ± 0.019 | 0.015 ± 0.001 |
| bin_omeinsum_high_d_12x12_contract_4_batch_4 | 0.036 ± 0.004 | **0.031 ± 0.002** | 0.136 ± 0.010 | 0.179 ± 0.024 | 0.035 ± 0.002 |
| bin_omeinsum_matmul_10x10 | 0.021 ± 0.000 | **0.016 ± 0.000** | 0.029 ± 0.001 | 0.075 ± 0.015 | 0.017 ± 0.001 |
| bin_outer_product_4096 | 18.667 ± 0.518 | 18.251 ± 0.455 | **15.924 ± 0.380** | 27.819 ± 2.043 | 256.783 ± 29.426 |
| bin_permuted_r4_abcd_dbef_acef_d32 | 20.253 ± 0.159 | **20.114 ± 0.055** | 27.491 ± 0.349 | 29.589 ± 2.601 | 32.159 ± 10.792 |
| gm_queen5_5_3.wcsp | 2817.904 ± 32.933 | 3166.418 ± 45.404 | **2428.407 ± 38.663** | 3840.877 ± 61.686 | 7512.988 ± 251.834 |
| lm_batch_likelihood_brackets_4_4d | **11.891 ± 0.211** | 16.417 ± 0.096 | 13.184 ± 0.105 | 18.429 ± 0.963 | 28.545 ± 19.215 |
| lm_batch_likelihood_sentence_3_12d | **23.083 ± 0.163** | 48.113 ± 0.849 | 51.917 ± 1.967 | 37.658 ± 9.895 | 64.501 ± 15.685 |
| lm_batch_likelihood_sentence_4_4d | **13.447 ± 0.222** | 24.058 ± 1.972 | 14.230 ± 0.286 | 19.206 ± 0.903 | 31.592 ± 19.658 |
| nary_matmul_chain_64 | **0.037 ± 0.001** | **0.037 ± 0.001** | 0.064 ± 0.004 | 0.165 ± 0.018 | 0.103 ± 0.058 |
| str_matrix_chain_multiplication_100 | **5.046 ± 0.095** | 8.310 ± 0.443 | 9.673 ± 0.063 | 12.986 ± 0.474 | 12.249 ± 11.789 |
| str_mps_varying_inner_product_200 | **10.640 ± 0.062** | 12.323 ± 0.718 | 21.902 ± 0.598 | 25.186 ± 0.249 | 23.917 ± 1.708 |
| str_nw_mera_closed_120 | **572.671 ± 20.245** | 619.534 ± 14.213 | 858.627 ± 9.365 | 915.270 ± 17.494 | 1100.176 ± 72.180 |
| str_nw_mera_open_26 | **506.166 ± 15.281** | 622.094 ± 12.210 | 527.165 ± 13.229 | 786.325 ± 14.149 | 1092.673 ± 60.154 |
| tensornetwork_permutation_focus_step409_316 | **148.441 ± 1.729** | 164.178 ± 4.253 | 298.726 ± 8.801 | 391.068 ± 20.584 | 447.607 ± 31.941 |
| tensornetwork_permutation_light_415 | 167.930 ± 1.354 | **131.863 ± 2.196** | 294.551 ± 7.863 | 407.585 ± 16.192 | 459.713 ± 39.625 |

##### Strategy: opt_size

Median ± IQR (ms). JULIA_NUM_THREADS=4, OMP_NUM_THREADS=4, RAYON_NUM_THREADS=4.

| Instance | tenferro-rs trace mode (ms) | tenferro-rs eager mode (ms) | PyTorch Python (ms) | JAX Python (XLA CPU dot) (ms) | OMEinsum.jl OpenBLAS (ms) |
|---|---:|---:|---:|---:|---:|
| bin_batched_matmul_b32_m128_n128_k128 | 1.273 ± 0.011 | **1.269 ± 0.011** | 1.858 ± 1.176 | 2.604 ± 0.645 | 9.802 ± 2.183 |
| bin_batched_matmul_b32_m64_n64_k64 | 0.206 ± 0.032 | **0.201 ± 0.002** | 0.293 ± 0.014 | 0.571 ± 0.019 | 0.625 ± 0.971 |
| bin_batched_outer_product_compact_j16_k16_o64_t64 | 0.324 ± 0.011 | 0.327 ± 0.010 | **0.077 ± 0.002** | 0.343 ± 0.021 | 1.673 ± 2.242 |
| bin_batched_outer_product_noncompact_j16_k16_o64_t64 | 0.253 ± 0.010 | 0.325 ± 0.012 | **0.078 ± 0.004** | 0.344 ± 0.022 | 5.234 ± 3.372 |
| bin_elementwise_mul_2048x2048 | **0.870 ± 0.054** | 0.891 ± 0.034 | 5.495 ± 0.369 | 9.184 ± 0.552 | 16.238 ± 0.337 |
| bin_elementwise_mul_512x512 | 0.060 ± 0.005 | **0.054 ± 0.004** | 0.058 ± 0.004 | 0.227 ± 0.014 | 0.111 ± 0.855 |
| bin_matmul_1024 | 19.034 ± 0.062 | **18.947 ± 0.038** | 31.165 ± 0.421 | 26.475 ± 1.019 | 39.319 ± 6.564 |
| bin_matmul_256 | 0.316 ± 0.011 | **0.309 ± 0.010** | 0.818 ± 0.005 | 0.585 ± 0.058 | 1.418 ± 0.700 |
| bin_omeinsum_batched_matmul_8x8_batch_4 | 0.011 ± 0.000 | **0.007 ± 0.000** | 0.028 ± 0.004 | 0.123 ± 0.019 | 0.015 ± 0.001 |
| bin_omeinsum_high_d_12x12_contract_4_batch_4 | 0.036 ± 0.004 | **0.031 ± 0.002** | 0.136 ± 0.010 | 0.179 ± 0.024 | 0.035 ± 0.002 |
| bin_omeinsum_matmul_10x10 | 0.021 ± 0.000 | **0.016 ± 0.000** | 0.029 ± 0.001 | 0.075 ± 0.015 | 0.017 ± 0.001 |
| bin_outer_product_4096 | 18.667 ± 0.518 | 18.251 ± 0.455 | **15.924 ± 0.380** | 27.819 ± 2.043 | 256.783 ± 29.426 |
| bin_permuted_r4_abcd_dbef_acef_d32 | 20.253 ± 0.159 | **20.114 ± 0.055** | 27.491 ± 0.349 | 29.589 ± 2.601 | 32.159 ± 10.792 |
| gm_queen5_5_3.wcsp | **873.087 ± 4.656** | 936.812 ± 6.581 | 1068.853 ± 15.599 | 1505.292 ± 34.341 | 2664.395 ± 51.381 |
| lm_batch_likelihood_brackets_4_4d | **12.168 ± 0.090** | 15.911 ± 0.270 | 13.744 ± 0.192 | 18.398 ± 1.491 | 25.640 ± 11.073 |
| lm_batch_likelihood_sentence_3_12d | **23.748 ± 0.197** | 48.133 ± 0.699 | 55.191 ± 1.395 | 40.280 ± 5.432 | 72.624 ± 42.659 |
| lm_batch_likelihood_sentence_4_4d | **11.378 ± 0.120** | 16.860 ± 0.177 | 14.469 ± 0.370 | 18.882 ± 0.771 | 29.312 ± 11.552 |
| nary_matmul_chain_64 | **0.037 ± 0.001** | **0.037 ± 0.001** | 0.064 ± 0.004 | 0.165 ± 0.018 | 0.103 ± 0.058 |
| str_matrix_chain_multiplication_100 | **5.669 ± 0.034** | 6.850 ± 0.152 | 9.622 ± 0.125 | 13.022 ± 0.930 | 11.937 ± 1.310 |
| str_mps_varying_inner_product_200 | **12.419 ± 0.259** | 14.421 ± 0.098 | 24.726 ± 0.196 | 27.309 ± 0.644 | 21.204 ± 5.307 |
| str_nw_mera_closed_120 | 614.447 ± 7.394 | **574.987 ± 9.554** | 679.575 ± 8.388 | 755.688 ± 34.059 | 849.116 ± 67.278 |
| str_nw_mera_open_26 | **510.398 ± 9.295** | 629.448 ± 8.336 | 535.782 ± 5.967 | 795.622 ± 33.595 | 1116.692 ± 33.057 |
| tensornetwork_permutation_focus_step409_316 | **148.441 ± 1.729** | 164.178 ± 4.253 | 298.726 ± 8.801 | 391.068 ± 20.584 | 447.607 ± 31.941 |
| tensornetwork_permutation_light_415 | 167.930 ± 1.354 | **131.863 ± 2.196** | 294.551 ± 7.863 | 407.585 ± 16.192 | 459.713 ± 39.625 |
