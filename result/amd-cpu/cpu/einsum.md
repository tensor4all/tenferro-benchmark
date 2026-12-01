# CPU Einsum Benchmark Results

- Target profile: `amd-cpu`
- tenferro-rs commit: `d87a554ba64117525dd5c2415b373f8ebd09891c`
- Benchmark commit: `49b6e33dc56a0fc77a55c4131e836f8be4182755`

Generated from the explicit runs below; each section retains its own provenance and thread settings.

## Threads: 1

Source report: `data/results/amd-cpu/cpu/einsum/20261201_175407/report.md`.


- Suite: `cpu/einsum`
- Target profile: `amd-cpu`
- Suite file: `benchmarks/cpu/einsum.yaml`
- Run metadata: `data/results/amd-cpu/cpu/einsum/20261201_175407/run.yaml`
- Timestamp: `2026-12-01T17:54:07.825379+00:00`

Latest run: `./scripts/run_all.sh 1`.

This file is generated from one suite run under `data/results/amd-cpu/cpu/einsum/20261201_175407`.

- tenferro-rs commit: `d87a554ba64117525dd5c2415b373f8ebd09891c`

### CPU Information

- Model: `Intel(R) Xeon(R) Platinum 8370C CPU @ 2.80GHz`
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

- `data/results/amd-cpu/cpu/einsum/20261201_175407/jax_cpu_t1_20261201_175407.log`
- `data/results/amd-cpu/cpu/einsum/20261201_175407/julia_omeinsum_t1_20261201_175407.log`
- `data/results/amd-cpu/cpu/einsum/20261201_175407/pytorch_cpu_t1_20261201_175407.log`
- `data/results/amd-cpu/cpu/einsum/20261201_175407/tenferro_eager_t1_20261201_175407.log`
- `data/results/amd-cpu/cpu/einsum/20261201_175407/tenferro_trace_t1_20261201_175407.log`

##### Strategy: opt_flops

Median ± IQR (ms). JULIA_NUM_THREADS=1, OMP_NUM_THREADS=1, RAYON_NUM_THREADS=1.

| Instance | tenferro-rs trace mode (ms) | tenferro-rs eager mode (ms) | PyTorch Python (ms) | JAX Python (XLA CPU dot) (ms) | OMEinsum.jl OpenBLAS (ms) |
|---|---:|---:|---:|---:|---:|
| bin_batched_matmul_b32_m128_n128_k128 | 2.699 ± 0.126 | **1.887 ± 0.015** | 1.926 ± 0.017 | 6.484 ± 0.217 | 10.569 ± 3.708 |
| bin_batched_matmul_b32_m64_n64_k64 | 0.439 ± 0.031 | **0.260 ± 0.003** | 0.294 ± 0.015 | 1.065 ± 0.104 | 1.509 ± 0.387 |
| bin_batched_outer_product_compact_j16_k16_o64_t64 | 0.720 ± 0.007 | 0.720 ± 0.012 | **0.350 ± 0.018** | 0.499 ± 0.019 | 1.349 ± 2.998 |
| bin_batched_outer_product_noncompact_j16_k16_o64_t64 | 2.148 ± 0.021 | 0.749 ± 0.007 | **0.348 ± 0.011** | 0.500 ± 0.018 | 6.180 ± 5.091 |
| bin_elementwise_mul_2048x2048 | 3.012 ± 0.206 | **2.545 ± 0.181** | 14.436 ± 0.197 | 17.685 ± 0.386 | 15.326 ± 2.403 |
| bin_elementwise_mul_512x512 | 0.215 ± 0.006 | **0.210 ± 0.005** | 0.236 ± 0.010 | 0.509 ± 0.021 | 0.348 ± 0.431 |
| bin_matmul_1024 | 42.147 ± 0.883 | 30.934 ± 0.487 | **27.155 ± 0.557** | 88.287 ± 0.987 | 54.140 ± 5.649 |
| bin_matmul_256 | 0.651 ± 0.055 | **0.441 ± 0.012** | 0.496 ± 0.015 | 1.640 ± 0.017 | 1.243 ± 0.586 |
| bin_omeinsum_batched_matmul_8x8_batch_4 | 0.010 ± 0.000 | **0.009 ± 0.004** | 0.041 ± 0.001 | 0.159 ± 0.019 | 0.014 ± 0.002 |
| bin_omeinsum_high_d_12x12_contract_4_batch_4 | **0.030 ± 0.001** | 0.032 ± 0.001 | 0.152 ± 0.004 | 0.245 ± 0.024 | 0.103 ± 0.021 |
| bin_omeinsum_matmul_10x10 | 0.019 ± 0.000 | **0.010 ± 0.000** | 0.033 ± 0.002 | 0.131 ± 0.014 | 0.029 ± 0.002 |
| bin_outer_product_4096 | 56.548 ± 0.498 | 55.026 ± 0.447 | **47.192 ± 0.865** | 49.794 ± 0.455 | 300.652 ± 40.202 |
| bin_permuted_r4_abcd_dbef_acef_d32 | 40.004 ± 0.616 | **36.442 ± 0.383** | 38.587 ± 1.029 | 95.156 ± 0.392 | 51.929 ± 4.284 |
| gm_queen5_5_3.wcsp | 6763.445 ± 122.963 | **4761.257 ± 43.507** | 5043.756 ± 67.346 | 5287.450 ± 70.665 | 7853.829 ± 59.843 |
| lm_batch_likelihood_brackets_4_4d | 28.304 ± 1.471 | 41.425 ± 1.927 | 37.785 ± 1.050 | **21.918 ± 1.525** | 47.622 ± 13.839 |
| lm_batch_likelihood_sentence_3_12d | 48.911 ± 0.820 | 102.850 ± 31.492 | **44.366 ± 2.225** | 115.192 ± 1.025 | 82.659 ± 14.947 |
| lm_batch_likelihood_sentence_4_4d | 31.690 ± 1.527 | 45.802 ± 1.594 | 36.545 ± 1.140 | **25.365 ± 0.619** | 48.172 ± 8.244 |
| nary_matmul_chain_64 | 0.034 ± 0.012 | **0.026 ± 0.001** | 0.055 ± 0.003 | 0.168 ± 0.010 | 0.094 ± 0.046 |
| str_matrix_chain_multiplication_100 | **9.257 ± 0.258** | 10.724 ± 0.128 | 11.423 ± 0.156 | 19.889 ± 0.171 | 21.831 ± 0.349 |
| str_mps_varying_inner_product_200 | **13.685 ± 0.174** | 15.434 ± 0.243 | 15.438 ± 0.233 | 28.384 ± 0.871 | 33.894 ± 2.350 |
| str_nw_mera_closed_120 | **1059.049 ± 16.006** | 1101.982 ± 16.273 | 1270.989 ± 11.725 | 2732.302 ± 28.551 | 1571.335 ± 35.194 |
| str_nw_mera_open_26 | **842.690 ± 6.694** | 1208.362 ± 8.911 | 860.978 ± 9.414 | 2210.171 ± 13.544 | 1365.305 ± 46.540 |
| tensornetwork_permutation_focus_step409_316 | **248.129 ± 2.955** | 405.711 ± 3.045 | 609.662 ± 3.217 | 789.598 ± 8.174 | 517.748 ± 53.289 |
| tensornetwork_permutation_light_415 | **254.822 ± 4.253** | 289.102 ± 2.041 | 573.382 ± 9.292 | 804.100 ± 15.621 | 518.699 ± 14.728 |

##### Strategy: opt_size

Median ± IQR (ms). JULIA_NUM_THREADS=1, OMP_NUM_THREADS=1, RAYON_NUM_THREADS=1.

| Instance | tenferro-rs trace mode (ms) | tenferro-rs eager mode (ms) | PyTorch Python (ms) | JAX Python (XLA CPU dot) (ms) | OMEinsum.jl OpenBLAS (ms) |
|---|---:|---:|---:|---:|---:|
| bin_batched_matmul_b32_m128_n128_k128 | 2.699 ± 0.126 | **1.887 ± 0.015** | 1.926 ± 0.017 | 6.484 ± 0.217 | 10.569 ± 3.708 |
| bin_batched_matmul_b32_m64_n64_k64 | 0.439 ± 0.031 | **0.260 ± 0.003** | 0.294 ± 0.015 | 1.065 ± 0.104 | 1.509 ± 0.387 |
| bin_batched_outer_product_compact_j16_k16_o64_t64 | 0.720 ± 0.007 | 0.720 ± 0.012 | **0.350 ± 0.018** | 0.499 ± 0.019 | 1.349 ± 2.998 |
| bin_batched_outer_product_noncompact_j16_k16_o64_t64 | 2.148 ± 0.021 | 0.749 ± 0.007 | **0.348 ± 0.011** | 0.500 ± 0.018 | 6.180 ± 5.091 |
| bin_elementwise_mul_2048x2048 | 3.012 ± 0.206 | **2.545 ± 0.181** | 14.436 ± 0.197 | 17.685 ± 0.386 | 15.326 ± 2.403 |
| bin_elementwise_mul_512x512 | 0.215 ± 0.006 | **0.210 ± 0.005** | 0.236 ± 0.010 | 0.509 ± 0.021 | 0.348 ± 0.431 |
| bin_matmul_1024 | 42.147 ± 0.883 | 30.934 ± 0.487 | **27.155 ± 0.557** | 88.287 ± 0.987 | 54.140 ± 5.649 |
| bin_matmul_256 | 0.651 ± 0.055 | **0.441 ± 0.012** | 0.496 ± 0.015 | 1.640 ± 0.017 | 1.243 ± 0.586 |
| bin_omeinsum_batched_matmul_8x8_batch_4 | 0.010 ± 0.000 | **0.009 ± 0.004** | 0.041 ± 0.001 | 0.159 ± 0.019 | 0.014 ± 0.002 |
| bin_omeinsum_high_d_12x12_contract_4_batch_4 | **0.030 ± 0.001** | 0.032 ± 0.001 | 0.152 ± 0.004 | 0.245 ± 0.024 | 0.103 ± 0.021 |
| bin_omeinsum_matmul_10x10 | 0.019 ± 0.000 | **0.010 ± 0.000** | 0.033 ± 0.002 | 0.131 ± 0.014 | 0.029 ± 0.002 |
| bin_outer_product_4096 | 56.548 ± 0.498 | 55.026 ± 0.447 | **47.192 ± 0.865** | 49.794 ± 0.455 | 300.652 ± 40.202 |
| bin_permuted_r4_abcd_dbef_acef_d32 | 40.004 ± 0.616 | **36.442 ± 0.383** | 38.587 ± 1.029 | 95.156 ± 0.392 | 51.929 ± 4.284 |
| gm_queen5_5_3.wcsp | 2005.068 ± 19.676 | **1932.104 ± 31.061** | 2191.174 ± 36.450 | 2435.619 ± 21.601 | 2803.201 ± 59.047 |
| lm_batch_likelihood_brackets_4_4d | 32.619 ± 1.654 | 37.417 ± 0.460 | 36.212 ± 0.709 | **23.800 ± 1.205** | 42.489 ± 12.082 |
| lm_batch_likelihood_sentence_3_12d | 57.748 ± 1.108 | 144.285 ± 1.794 | **49.270 ± 1.875** | 105.182 ± 1.573 | 109.947 ± 42.729 |
| lm_batch_likelihood_sentence_4_4d | 29.771 ± 1.113 | 42.375 ± 1.640 | 35.068 ± 1.067 | **25.194 ± 0.336** | 40.456 ± 41.947 |
| nary_matmul_chain_64 | 0.034 ± 0.012 | **0.026 ± 0.001** | 0.055 ± 0.003 | 0.168 ± 0.010 | 0.094 ± 0.046 |
| str_matrix_chain_multiplication_100 | **10.604 ± 0.163** | 11.565 ± 0.286 | 11.433 ± 0.202 | 20.280 ± 3.277 | 22.254 ± 0.983 |
| str_mps_varying_inner_product_200 | **14.711 ± 0.342** | 15.872 ± 0.397 | 15.647 ± 0.475 | 29.721 ± 1.125 | 28.010 ± 2.410 |
| str_nw_mera_closed_120 | 1019.745 ± 11.407 | **975.987 ± 13.613** | 1012.444 ± 8.965 | 2410.886 ± 15.797 | 1250.766 ± 20.828 |
| str_nw_mera_open_26 | **847.949 ± 12.067** | 1222.809 ± 21.116 | 876.029 ± 5.647 | 2257.830 ± 24.951 | 1377.903 ± 58.738 |
| tensornetwork_permutation_focus_step409_316 | **248.129 ± 2.955** | 405.711 ± 3.045 | 609.662 ± 3.217 | 789.598 ± 8.174 | 517.748 ± 53.289 |
| tensornetwork_permutation_light_415 | **254.822 ± 4.253** | 289.102 ± 2.041 | 573.382 ± 9.292 | 804.100 ± 15.621 | 518.699 ± 14.728 |

## Threads: 4

Source report: `data/results/amd-cpu/cpu/einsum/20261201_183057/report.md`.


- Suite: `cpu/einsum`
- Target profile: `amd-cpu`
- Suite file: `benchmarks/cpu/einsum.yaml`
- Run metadata: `data/results/amd-cpu/cpu/einsum/20261201_183057/run.yaml`
- Timestamp: `2026-12-01T18:30:57.320211+00:00`

Latest run: `./scripts/run_all.sh 4`.

This file is generated from one suite run under `data/results/amd-cpu/cpu/einsum/20261201_183057`.

- tenferro-rs commit: `d87a554ba64117525dd5c2415b373f8ebd09891c`

### CPU Information

- Model: `Intel(R) Xeon(R) Platinum 8370C CPU @ 2.80GHz`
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

- `data/results/amd-cpu/cpu/einsum/20261201_183057/jax_cpu_t4_20261201_183057.log`
- `data/results/amd-cpu/cpu/einsum/20261201_183057/julia_omeinsum_t4_20261201_183057.log`
- `data/results/amd-cpu/cpu/einsum/20261201_183057/pytorch_cpu_t4_20261201_183057.log`
- `data/results/amd-cpu/cpu/einsum/20261201_183057/tenferro_eager_t4_20261201_183057.log`
- `data/results/amd-cpu/cpu/einsum/20261201_183057/tenferro_trace_t4_20261201_183057.log`

##### Strategy: opt_flops

Median ± IQR (ms). JULIA_NUM_THREADS=4, OMP_NUM_THREADS=4, RAYON_NUM_THREADS=4.

| Instance | tenferro-rs trace mode (ms) | tenferro-rs eager mode (ms) | PyTorch Python (ms) | JAX Python (XLA CPU dot) (ms) | OMEinsum.jl OpenBLAS (ms) |
|---|---:|---:|---:|---:|---:|
| bin_batched_matmul_b32_m128_n128_k128 | 1.723 ± 0.035 | 1.416 ± 0.037 | **0.998 ± 0.055** | 3.851 ± 0.550 | 15.892 ± 6.576 |
| bin_batched_matmul_b32_m64_n64_k64 | 0.448 ± 0.016 | 0.332 ± 0.016 | **0.195 ± 0.010** | 0.994 ± 0.041 | 1.458 ± 1.023 |
| bin_batched_outer_product_compact_j16_k16_o64_t64 | 0.369 ± 0.016 | 0.361 ± 0.017 | **0.209 ± 0.019** | 0.512 ± 0.035 | 3.315 ± 3.110 |
| bin_batched_outer_product_noncompact_j16_k16_o64_t64 | 0.337 ± 0.013 | 0.366 ± 0.013 | **0.205 ± 0.010** | 0.520 ± 0.037 | 4.778 ± 4.970 |
| bin_elementwise_mul_2048x2048 | 1.066 ± 0.253 | **1.062 ± 0.222** | 5.790 ± 0.153 | 9.623 ± 0.137 | 17.375 ± 0.408 |
| bin_elementwise_mul_512x512 | 0.136 ± 0.002 | **0.130 ± 0.006** | 0.149 ± 0.016 | 0.412 ± 0.020 | 0.358 ± 0.489 |
| bin_matmul_1024 | 22.777 ± 0.349 | 24.893 ± 0.091 | **14.536 ± 0.213** | 44.585 ± 0.482 | 46.592 ± 11.729 |
| bin_matmul_256 | 0.370 ± 0.018 | **0.271 ± 0.020** | 0.296 ± 0.016 | 1.000 ± 0.071 | 1.354 ± 0.278 |
| bin_omeinsum_batched_matmul_8x8_batch_4 | 0.014 ± 0.000 | **0.009 ± 0.000** | 0.040 ± 0.005 | 0.159 ± 0.018 | 0.013 ± 0.002 |
| bin_omeinsum_high_d_12x12_contract_4_batch_4 | **0.043 ± 0.001** | 0.045 ± 0.001 | 0.205 ± 0.013 | 0.228 ± 0.030 | 0.071 ± 0.013 |
| bin_omeinsum_matmul_10x10 | 0.033 ± 0.001 | **0.025 ± 0.001** | 0.032 ± 0.001 | 0.110 ± 0.012 | 0.029 ± 0.001 |
| bin_outer_product_4096 | 21.155 ± 0.232 | 21.420 ± 0.635 | **17.901 ± 0.128** | 26.507 ± 0.441 | 288.853 ± 27.765 |
| bin_permuted_r4_abcd_dbef_acef_d32 | 17.675 ± 0.600 | **16.335 ± 0.270** | 18.519 ± 0.346 | 50.045 ± 3.068 | 42.467 ± 9.854 |
| gm_queen5_5_3.wcsp | 3488.806 ± 22.310 | 4155.378 ± 49.707 | **2379.681 ± 49.002** | 3553.177 ± 56.595 | 7287.544 ± 68.330 |
| lm_batch_likelihood_brackets_4_4d | **16.679 ± 1.176** | 24.675 ± 0.613 | 19.836 ± 0.666 | 31.571 ± 1.688 | 58.942 ± 16.941 |
| lm_batch_likelihood_sentence_3_12d | 25.527 ± 1.246 | 89.245 ± 1.327 | **23.159 ± 0.484** | 67.646 ± 3.702 | 73.758 ± 11.757 |
| lm_batch_likelihood_sentence_4_4d | **19.118 ± 0.728** | 26.019 ± 0.726 | 21.266 ± 0.798 | 32.043 ± 1.869 | 54.402 ± 10.048 |
| nary_matmul_chain_64 | 0.052 ± 0.003 | **0.050 ± 0.004** | 0.063 ± 0.002 | 0.170 ± 0.006 | 0.108 ± 0.041 |
| str_matrix_chain_multiplication_100 | **7.607 ± 0.169** | 9.163 ± 0.193 | 8.528 ± 0.142 | 18.633 ± 0.851 | 24.959 ± 1.063 |
| str_mps_varying_inner_product_200 | **14.330 ± 0.320** | 17.165 ± 0.241 | 17.543 ± 0.481 | 36.486 ± 1.533 | 33.931 ± 2.240 |
| str_nw_mera_closed_120 | **511.138 ± 7.133** | 601.095 ± 11.920 | 710.551 ± 24.297 | 1285.225 ± 11.909 | 1133.556 ± 39.959 |
| str_nw_mera_open_26 | 452.659 ± 7.423 | 649.489 ± 10.886 | **446.886 ± 12.946** | 1051.520 ± 11.083 | 1097.722 ± 41.909 |
| tensornetwork_permutation_focus_step409_316 | **155.937 ± 1.327** | 232.725 ± 2.424 | 326.165 ± 8.582 | 430.458 ± 8.338 | 515.079 ± 24.576 |
| tensornetwork_permutation_light_415 | 184.754 ± 0.939 | **143.498 ± 1.924** | 313.273 ± 3.811 | 438.456 ± 8.043 | 508.609 ± 24.145 |

##### Strategy: opt_size

Median ± IQR (ms). JULIA_NUM_THREADS=4, OMP_NUM_THREADS=4, RAYON_NUM_THREADS=4.

| Instance | tenferro-rs trace mode (ms) | tenferro-rs eager mode (ms) | PyTorch Python (ms) | JAX Python (XLA CPU dot) (ms) | OMEinsum.jl OpenBLAS (ms) |
|---|---:|---:|---:|---:|---:|
| bin_batched_matmul_b32_m128_n128_k128 | 1.723 ± 0.035 | 1.416 ± 0.037 | **0.998 ± 0.055** | 3.851 ± 0.550 | 15.892 ± 6.576 |
| bin_batched_matmul_b32_m64_n64_k64 | 0.448 ± 0.016 | 0.332 ± 0.016 | **0.195 ± 0.010** | 0.994 ± 0.041 | 1.458 ± 1.023 |
| bin_batched_outer_product_compact_j16_k16_o64_t64 | 0.369 ± 0.016 | 0.361 ± 0.017 | **0.209 ± 0.019** | 0.512 ± 0.035 | 3.315 ± 3.110 |
| bin_batched_outer_product_noncompact_j16_k16_o64_t64 | 0.337 ± 0.013 | 0.366 ± 0.013 | **0.205 ± 0.010** | 0.520 ± 0.037 | 4.778 ± 4.970 |
| bin_elementwise_mul_2048x2048 | 1.066 ± 0.253 | **1.062 ± 0.222** | 5.790 ± 0.153 | 9.623 ± 0.137 | 17.375 ± 0.408 |
| bin_elementwise_mul_512x512 | 0.136 ± 0.002 | **0.130 ± 0.006** | 0.149 ± 0.016 | 0.412 ± 0.020 | 0.358 ± 0.489 |
| bin_matmul_1024 | 22.777 ± 0.349 | 24.893 ± 0.091 | **14.536 ± 0.213** | 44.585 ± 0.482 | 46.592 ± 11.729 |
| bin_matmul_256 | 0.370 ± 0.018 | **0.271 ± 0.020** | 0.296 ± 0.016 | 1.000 ± 0.071 | 1.354 ± 0.278 |
| bin_omeinsum_batched_matmul_8x8_batch_4 | 0.014 ± 0.000 | **0.009 ± 0.000** | 0.040 ± 0.005 | 0.159 ± 0.018 | 0.013 ± 0.002 |
| bin_omeinsum_high_d_12x12_contract_4_batch_4 | **0.043 ± 0.001** | 0.045 ± 0.001 | 0.205 ± 0.013 | 0.228 ± 0.030 | 0.071 ± 0.013 |
| bin_omeinsum_matmul_10x10 | 0.033 ± 0.001 | **0.025 ± 0.001** | 0.032 ± 0.001 | 0.110 ± 0.012 | 0.029 ± 0.001 |
| bin_outer_product_4096 | 21.155 ± 0.232 | 21.420 ± 0.635 | **17.901 ± 0.128** | 26.507 ± 0.441 | 288.853 ± 27.765 |
| bin_permuted_r4_abcd_dbef_acef_d32 | 17.675 ± 0.600 | **16.335 ± 0.270** | 18.519 ± 0.346 | 50.045 ± 3.068 | 42.467 ± 9.854 |
| gm_queen5_5_3.wcsp | **953.542 ± 14.783** | 1058.036 ± 10.863 | 1008.813 ± 47.949 | 1567.570 ± 14.507 | 2638.758 ± 46.475 |
| lm_batch_likelihood_brackets_4_4d | **19.695 ± 0.444** | 23.858 ± 1.153 | 21.440 ± 1.007 | 30.527 ± 4.761 | 50.258 ± 3.250 |
| lm_batch_likelihood_sentence_3_12d | 29.272 ± 0.534 | 94.320 ± 1.355 | **26.484 ± 0.862** | 64.463 ± 1.928 | 82.738 ± 52.332 |
| lm_batch_likelihood_sentence_4_4d | **17.839 ± 0.692** | 25.759 ± 0.832 | 21.221 ± 0.892 | 30.578 ± 1.549 | 51.371 ± 11.890 |
| nary_matmul_chain_64 | 0.052 ± 0.003 | **0.050 ± 0.004** | 0.063 ± 0.002 | 0.170 ± 0.006 | 0.108 ± 0.041 |
| str_matrix_chain_multiplication_100 | 8.840 ± 0.251 | 10.294 ± 0.288 | **8.711 ± 0.153** | 18.266 ± 1.665 | 25.182 ± 2.146 |
| str_mps_varying_inner_product_200 | **18.522 ± 0.207** | 20.268 ± 0.263 | 18.803 ± 0.336 | 35.904 ± 2.294 | 27.744 ± 6.323 |
| str_nw_mera_closed_120 | 559.288 ± 5.120 | **532.439 ± 9.315** | 576.697 ± 18.958 | 1149.538 ± 21.866 | 888.997 ± 26.035 |
| str_nw_mera_open_26 | 473.343 ± 6.212 | 652.434 ± 8.001 | **458.410 ± 20.456** | 1064.886 ± 10.794 | 1111.184 ± 36.294 |
| tensornetwork_permutation_focus_step409_316 | **155.937 ± 1.327** | 232.725 ± 2.424 | 326.165 ± 8.582 | 430.458 ± 8.338 | 515.079 ± 24.576 |
| tensornetwork_permutation_light_415 | 184.754 ± 0.939 | **143.498 ± 1.924** | 313.273 ± 3.811 | 438.456 ± 8.043 | 508.609 ± 24.145 |
