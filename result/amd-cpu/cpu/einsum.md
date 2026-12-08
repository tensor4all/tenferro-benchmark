# CPU Einsum Benchmark Results

- Target profile: `amd-cpu`
- tenferro-rs commit: `d87a554ba64117525dd5c2415b373f8ebd09891c`
- Benchmark commit: `e10c636d662fe57c4b0cb80a6a6b269401a478d2`

Generated from the explicit runs below; each section retains its own provenance and thread settings.

## Threads: 1

Source report: `data/results/amd-cpu/cpu/einsum/20261208_175212/report.md`.


- Suite: `cpu/einsum`
- Target profile: `amd-cpu`
- Suite file: `benchmarks/cpu/einsum.yaml`
- Run metadata: `data/results/amd-cpu/cpu/einsum/20261208_175212/run.yaml`
- Timestamp: `2026-12-08T17:52:12.103845+00:00`

Latest run: `./scripts/run_all.sh 1`.

This file is generated from one suite run under `data/results/amd-cpu/cpu/einsum/20261208_175212`.

- tenferro-rs commit: `d87a554ba64117525dd5c2415b373f8ebd09891c`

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
- Python platform: `Linux-7.0.0-1018-aws-x86_64-with-glibc2.39`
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

- `data/results/amd-cpu/cpu/einsum/20261208_175212/jax_cpu_t1_20261208_175212.log`
- `data/results/amd-cpu/cpu/einsum/20261208_175212/julia_omeinsum_t1_20261208_175212.log`
- `data/results/amd-cpu/cpu/einsum/20261208_175212/pytorch_cpu_t1_20261208_175212.log`
- `data/results/amd-cpu/cpu/einsum/20261208_175212/tenferro_eager_t1_20261208_175212.log`
- `data/results/amd-cpu/cpu/einsum/20261208_175212/tenferro_trace_t1_20261208_175212.log`

##### Strategy: opt_flops

Median ± IQR (ms). JULIA_NUM_THREADS=1, OMP_NUM_THREADS=1, RAYON_NUM_THREADS=1.

| Instance | tenferro-rs trace mode (ms) | tenferro-rs eager mode (ms) | PyTorch Python (ms) | JAX Python (XLA CPU dot) (ms) | OMEinsum.jl OpenBLAS (ms) |
|---|---:|---:|---:|---:|---:|
| bin_batched_matmul_b32_m128_n128_k128 | 1.992 ± 0.025 | 1.447 ± 0.034 | **1.388 ± 0.058** | 3.836 ± 0.036 | 7.517 ± 3.535 |
| bin_batched_matmul_b32_m64_n64_k64 | 0.314 ± 0.032 | **0.186 ± 0.015** | 0.226 ± 0.036 | 0.745 ± 0.019 | 0.626 ± 1.013 |
| bin_batched_outer_product_compact_j16_k16_o64_t64 | 0.951 ± 0.005 | 0.949 ± 0.012 | **0.329 ± 0.031** | 0.506 ± 0.023 | 2.372 ± 1.588 |
| bin_batched_outer_product_noncompact_j16_k16_o64_t64 | 0.737 ± 0.030 | 0.972 ± 0.011 | **0.336 ± 0.018** | 0.518 ± 0.032 | 4.576 ± 4.606 |
| bin_elementwise_mul_2048x2048 | **1.416 ± 0.021** | 1.429 ± 0.022 | 9.665 ± 0.284 | 14.610 ± 0.133 | 12.748 ± 2.280 |
| bin_elementwise_mul_512x512 | 0.220 ± 0.023 | **0.219 ± 0.015** | 0.249 ± 0.022 | 0.506 ± 0.036 | 0.237 ± 0.428 |
| bin_matmul_1024 | 27.084 ± 0.263 | 21.978 ± 0.065 | **20.202 ± 0.123** | 54.137 ± 0.308 | 51.498 ± 4.837 |
| bin_matmul_256 | 0.460 ± 0.039 | **0.331 ± 0.016** | 0.395 ± 0.026 | 1.058 ± 0.024 | 0.745 ± 0.084 |
| bin_omeinsum_batched_matmul_8x8_batch_4 | 0.008 ± 0.002 | **0.006 ± 0.000** | 0.018 ± 0.006 | 0.115 ± 0.014 | 0.008 ± 0.001 |
| bin_omeinsum_high_d_12x12_contract_4_batch_4 | 0.027 ± 0.002 | **0.022 ± 0.001** | 0.073 ± 0.008 | 0.147 ± 0.010 | 0.031 ± 0.017 |
| bin_omeinsum_matmul_10x10 | 0.014 ± 0.000 | **0.009 ± 0.000** | 0.015 ± 0.001 | 0.070 ± 0.006 | 0.014 ± 0.002 |
| bin_outer_product_4096 | 43.925 ± 0.440 | 43.532 ± 0.368 | **36.521 ± 0.209** | 39.160 ± 0.387 | 275.671 ± 34.119 |
| bin_permuted_r4_abcd_dbef_acef_d32 | 25.040 ± 0.330 | **22.374 ± 0.091** | 30.838 ± 0.376 | 58.814 ± 0.751 | 42.804 ± 8.743 |
| gm_queen5_5_3.wcsp | 4680.025 ± 33.474 | **3681.599 ± 46.446** | 4288.002 ± 25.825 | 4698.229 ± 32.522 | 6605.040 ± 104.853 |
| lm_batch_likelihood_brackets_4_4d | 15.995 ± 0.139 | 25.688 ± 0.535 | 20.957 ± 0.227 | **15.148 ± 0.144** | 32.442 ± 20.282 |
| lm_batch_likelihood_sentence_3_12d | 29.443 ± 0.527 | 63.519 ± 1.653 | **26.249 ± 0.467** | 74.000 ± 1.408 | 58.524 ± 19.747 |
| lm_batch_likelihood_sentence_4_4d | 18.451 ± 0.114 | 26.306 ± 0.665 | 24.938 ± 0.351 | **17.951 ± 0.224** | 29.254 ± 1.843 |
| nary_matmul_chain_64 | 0.027 ± 0.003 | **0.022 ± 0.000** | 0.037 ± 0.007 | 0.130 ± 0.009 | 0.048 ± 0.020 |
| str_matrix_chain_multiplication_100 | **6.147 ± 0.149** | 6.615 ± 0.150 | 6.734 ± 0.505 | 14.143 ± 0.742 | 12.908 ± 0.514 |
| str_mps_varying_inner_product_200 | 9.484 ± 0.281 | 8.645 ± 0.255 | **8.319 ± 0.622** | 20.159 ± 2.230 | 18.467 ± 7.505 |
| str_nw_mera_closed_120 | **725.611 ± 5.088** | 770.816 ± 4.232 | 1020.559 ± 13.583 | 2090.837 ± 13.296 | 1263.927 ± 15.474 |
| str_nw_mera_open_26 | **587.259 ± 5.277** | 844.240 ± 3.890 | 658.476 ± 6.481 | 1705.798 ± 29.476 | 1140.221 ± 55.102 |
| tensornetwork_permutation_focus_step409_316 | **188.648 ± 1.033** | 311.450 ± 5.799 | 450.884 ± 2.795 | 660.110 ± 14.153 | 407.226 ± 52.598 |
| tensornetwork_permutation_light_415 | **193.158 ± 1.654** | 225.478 ± 1.612 | 414.987 ± 3.422 | 679.873 ± 10.986 | 417.886 ± 14.423 |

##### Strategy: opt_size

Median ± IQR (ms). JULIA_NUM_THREADS=1, OMP_NUM_THREADS=1, RAYON_NUM_THREADS=1.

| Instance | tenferro-rs trace mode (ms) | tenferro-rs eager mode (ms) | PyTorch Python (ms) | JAX Python (XLA CPU dot) (ms) | OMEinsum.jl OpenBLAS (ms) |
|---|---:|---:|---:|---:|---:|
| bin_batched_matmul_b32_m128_n128_k128 | 1.992 ± 0.025 | 1.447 ± 0.034 | **1.388 ± 0.058** | 3.836 ± 0.036 | 7.517 ± 3.535 |
| bin_batched_matmul_b32_m64_n64_k64 | 0.314 ± 0.032 | **0.186 ± 0.015** | 0.226 ± 0.036 | 0.745 ± 0.019 | 0.626 ± 1.013 |
| bin_batched_outer_product_compact_j16_k16_o64_t64 | 0.951 ± 0.005 | 0.949 ± 0.012 | **0.329 ± 0.031** | 0.506 ± 0.023 | 2.372 ± 1.588 |
| bin_batched_outer_product_noncompact_j16_k16_o64_t64 | 0.737 ± 0.030 | 0.972 ± 0.011 | **0.336 ± 0.018** | 0.518 ± 0.032 | 4.576 ± 4.606 |
| bin_elementwise_mul_2048x2048 | **1.416 ± 0.021** | 1.429 ± 0.022 | 9.665 ± 0.284 | 14.610 ± 0.133 | 12.748 ± 2.280 |
| bin_elementwise_mul_512x512 | 0.220 ± 0.023 | **0.219 ± 0.015** | 0.249 ± 0.022 | 0.506 ± 0.036 | 0.237 ± 0.428 |
| bin_matmul_1024 | 27.084 ± 0.263 | 21.978 ± 0.065 | **20.202 ± 0.123** | 54.137 ± 0.308 | 51.498 ± 4.837 |
| bin_matmul_256 | 0.460 ± 0.039 | **0.331 ± 0.016** | 0.395 ± 0.026 | 1.058 ± 0.024 | 0.745 ± 0.084 |
| bin_omeinsum_batched_matmul_8x8_batch_4 | 0.008 ± 0.002 | **0.006 ± 0.000** | 0.018 ± 0.006 | 0.115 ± 0.014 | 0.008 ± 0.001 |
| bin_omeinsum_high_d_12x12_contract_4_batch_4 | 0.027 ± 0.002 | **0.022 ± 0.001** | 0.073 ± 0.008 | 0.147 ± 0.010 | 0.031 ± 0.017 |
| bin_omeinsum_matmul_10x10 | 0.014 ± 0.000 | **0.009 ± 0.000** | 0.015 ± 0.001 | 0.070 ± 0.006 | 0.014 ± 0.002 |
| bin_outer_product_4096 | 43.925 ± 0.440 | 43.532 ± 0.368 | **36.521 ± 0.209** | 39.160 ± 0.387 | 275.671 ± 34.119 |
| bin_permuted_r4_abcd_dbef_acef_d32 | 25.040 ± 0.330 | **22.374 ± 0.091** | 30.838 ± 0.376 | 58.814 ± 0.751 | 42.804 ± 8.743 |
| gm_queen5_5_3.wcsp | **1382.171 ± 23.198** | 1459.413 ± 10.059 | 1770.651 ± 13.599 | 1927.705 ± 20.454 | 2299.319 ± 13.213 |
| lm_batch_likelihood_brackets_4_4d | 18.232 ± 0.112 | 26.078 ± 0.325 | 20.096 ± 0.148 | **15.144 ± 0.285** | 33.344 ± 17.618 |
| lm_batch_likelihood_sentence_3_12d | 32.342 ± 0.399 | 93.233 ± 1.818 | **28.744 ± 1.500** | 86.959 ± 1.715 | 95.290 ± 47.028 |
| lm_batch_likelihood_sentence_4_4d | **16.707 ± 0.089** | 32.762 ± 0.943 | 19.953 ± 0.151 | 17.023 ± 0.155 | 28.518 ± 41.043 |
| nary_matmul_chain_64 | 0.027 ± 0.003 | **0.022 ± 0.000** | 0.037 ± 0.007 | 0.130 ± 0.009 | 0.048 ± 0.020 |
| str_matrix_chain_multiplication_100 | 7.593 ± 0.125 | 7.247 ± 0.270 | **6.330 ± 0.129** | 14.613 ± 0.161 | 13.578 ± 1.135 |
| str_mps_varying_inner_product_200 | 10.880 ± 0.197 | 9.185 ± 0.385 | **8.312 ± 0.594** | 24.700 ± 6.369 | 17.113 ± 1.085 |
| str_nw_mera_closed_120 | 681.055 ± 4.701 | **657.484 ± 12.155** | 771.023 ± 3.632 | 1746.570 ± 10.509 | 1015.434 ± 28.658 |
| str_nw_mera_open_26 | **585.136 ± 6.233** | 845.488 ± 3.031 | 670.786 ± 8.612 | 1733.189 ± 36.733 | 1122.272 ± 45.406 |
| tensornetwork_permutation_focus_step409_316 | **188.648 ± 1.033** | 311.450 ± 5.799 | 450.884 ± 2.795 | 660.110 ± 14.153 | 407.226 ± 52.598 |
| tensornetwork_permutation_light_415 | **193.158 ± 1.654** | 225.478 ± 1.612 | 414.987 ± 3.422 | 679.873 ± 10.986 | 417.886 ± 14.423 |

## Threads: 4

Source report: `data/results/amd-cpu/cpu/einsum/20261208_182044/report.md`.


- Suite: `cpu/einsum`
- Target profile: `amd-cpu`
- Suite file: `benchmarks/cpu/einsum.yaml`
- Run metadata: `data/results/amd-cpu/cpu/einsum/20261208_182044/run.yaml`
- Timestamp: `2026-12-08T18:20:44.093635+00:00`

Latest run: `./scripts/run_all.sh 4`.

This file is generated from one suite run under `data/results/amd-cpu/cpu/einsum/20261208_182044`.

- tenferro-rs commit: `d87a554ba64117525dd5c2415b373f8ebd09891c`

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
- Python platform: `Linux-7.0.0-1018-aws-x86_64-with-glibc2.39`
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

- `data/results/amd-cpu/cpu/einsum/20261208_182044/jax_cpu_t4_20261208_182044.log`
- `data/results/amd-cpu/cpu/einsum/20261208_182044/julia_omeinsum_t4_20261208_182044.log`
- `data/results/amd-cpu/cpu/einsum/20261208_182044/pytorch_cpu_t4_20261208_182044.log`
- `data/results/amd-cpu/cpu/einsum/20261208_182044/tenferro_eager_t4_20261208_182044.log`
- `data/results/amd-cpu/cpu/einsum/20261208_182044/tenferro_trace_t4_20261208_182044.log`

##### Strategy: opt_flops

Median ± IQR (ms). JULIA_NUM_THREADS=4, OMP_NUM_THREADS=4, RAYON_NUM_THREADS=4.

| Instance | tenferro-rs trace mode (ms) | tenferro-rs eager mode (ms) | PyTorch Python (ms) | JAX Python (XLA CPU dot) (ms) | OMEinsum.jl OpenBLAS (ms) |
|---|---:|---:|---:|---:|---:|
| bin_batched_matmul_b32_m128_n128_k128 | 1.528 ± 0.063 | 1.226 ± 0.039 | **0.778 ± 0.036** | 2.578 ± 0.445 | 7.075 ± 3.299 |
| bin_batched_matmul_b32_m64_n64_k64 | 0.413 ± 0.028 | 0.358 ± 0.030 | **0.120 ± 0.022** | 0.664 ± 0.021 | 0.582 ± 0.214 |
| bin_batched_outer_product_compact_j16_k16_o64_t64 | 0.343 ± 0.026 | 0.340 ± 0.023 | **0.185 ± 0.013** | 0.405 ± 0.036 | 0.659 ± 0.314 |
| bin_batched_outer_product_noncompact_j16_k16_o64_t64 | 0.252 ± 0.027 | 0.335 ± 0.032 | **0.186 ± 0.023** | 0.410 ± 0.022 | 3.877 ± 2.938 |
| bin_elementwise_mul_2048x2048 | 0.615 ± 0.020 | **0.605 ± 0.021** | 4.398 ± 0.150 | 7.803 ± 0.093 | 12.124 ± 1.698 |
| bin_elementwise_mul_512x512 | 0.122 ± 0.004 | **0.120 ± 0.004** | 0.129 ± 0.003 | 0.386 ± 0.074 | 0.238 ± 0.429 |
| bin_matmul_1024 | 15.014 ± 0.148 | 13.899 ± 0.109 | **10.460 ± 0.086** | 27.376 ± 0.445 | 43.143 ± 5.588 |
| bin_matmul_256 | 0.285 ± 0.021 | **0.213 ± 0.013** | **0.213 ± 0.021** | 0.685 ± 0.066 | 0.601 ± 0.042 |
| bin_omeinsum_batched_matmul_8x8_batch_4 | 0.008 ± 0.000 | **0.007 ± 0.000** | 0.021 ± 0.000 | 0.109 ± 0.020 | 0.008 ± 0.001 |
| bin_omeinsum_high_d_12x12_contract_4_batch_4 | **0.027 ± 0.001** | 0.030 ± 0.001 | 0.091 ± 0.005 | 0.182 ± 0.023 | 0.029 ± 0.001 |
| bin_omeinsum_matmul_10x10 | 0.017 ± 0.001 | **0.011 ± 0.000** | 0.018 ± 0.001 | 0.071 ± 0.011 | 0.014 ± 0.001 |
| bin_outer_product_4096 | 16.793 ± 0.574 | 16.874 ± 0.480 | **14.053 ± 0.325** | 21.925 ± 0.192 | 261.632 ± 38.830 |
| bin_permuted_r4_abcd_dbef_acef_d32 | 12.289 ± 0.066 | **11.773 ± 0.062** | 14.274 ± 0.204 | 30.956 ± 1.855 | 35.654 ± 9.948 |
| gm_queen5_5_3.wcsp | 2404.617 ± 23.054 | 2624.644 ± 50.242 | **1818.757 ± 39.847** | 3030.592 ± 30.888 | 5968.902 ± 95.944 |
| lm_batch_likelihood_brackets_4_4d | **9.690 ± 0.069** | 15.273 ± 0.320 | 10.336 ± 0.098 | 20.581 ± 0.808 | 33.340 ± 15.972 |
| lm_batch_likelihood_sentence_3_12d | 15.283 ± 0.172 | 63.244 ± 0.664 | **13.869 ± 0.265** | 47.355 ± 7.093 | 53.858 ± 7.189 |
| lm_batch_likelihood_sentence_4_4d | **10.484 ± 0.104** | 15.605 ± 0.236 | 11.350 ± 0.171 | 22.434 ± 1.073 | 25.246 ± 7.012 |
| nary_matmul_chain_64 | 0.045 ± 0.010 | 0.044 ± 0.001 | **0.038 ± 0.003** | 0.110 ± 0.015 | 0.052 ± 0.019 |
| str_matrix_chain_multiplication_100 | **4.325 ± 0.075** | 5.428 ± 0.086 | 4.533 ± 0.145 | 12.455 ± 0.517 | 13.532 ± 0.626 |
| str_mps_varying_inner_product_200 | **8.828 ± 0.143** | 10.084 ± 0.318 | 8.855 ± 0.155 | 24.989 ± 0.302 | 18.527 ± 1.999 |
| str_nw_mera_closed_120 | **384.317 ± 5.487** | 426.603 ± 8.913 | 540.277 ± 9.592 | 896.461 ± 13.763 | 841.802 ± 53.326 |
| str_nw_mera_open_26 | 349.789 ± 6.753 | 436.582 ± 8.700 | **325.779 ± 11.047** | 750.226 ± 11.478 | 855.805 ± 52.654 |
| tensornetwork_permutation_focus_step409_316 | **119.617 ± 1.520** | 142.905 ± 3.314 | 206.478 ± 4.146 | 338.959 ± 10.042 | 367.189 ± 26.332 |
| tensornetwork_permutation_light_415 | 137.218 ± 2.088 | **102.885 ± 1.779** | 201.336 ± 2.434 | 347.395 ± 9.366 | 354.793 ± 41.360 |

##### Strategy: opt_size

Median ± IQR (ms). JULIA_NUM_THREADS=4, OMP_NUM_THREADS=4, RAYON_NUM_THREADS=4.

| Instance | tenferro-rs trace mode (ms) | tenferro-rs eager mode (ms) | PyTorch Python (ms) | JAX Python (XLA CPU dot) (ms) | OMEinsum.jl OpenBLAS (ms) |
|---|---:|---:|---:|---:|---:|
| bin_batched_matmul_b32_m128_n128_k128 | 1.528 ± 0.063 | 1.226 ± 0.039 | **0.778 ± 0.036** | 2.578 ± 0.445 | 7.075 ± 3.299 |
| bin_batched_matmul_b32_m64_n64_k64 | 0.413 ± 0.028 | 0.358 ± 0.030 | **0.120 ± 0.022** | 0.664 ± 0.021 | 0.582 ± 0.214 |
| bin_batched_outer_product_compact_j16_k16_o64_t64 | 0.343 ± 0.026 | 0.340 ± 0.023 | **0.185 ± 0.013** | 0.405 ± 0.036 | 0.659 ± 0.314 |
| bin_batched_outer_product_noncompact_j16_k16_o64_t64 | 0.252 ± 0.027 | 0.335 ± 0.032 | **0.186 ± 0.023** | 0.410 ± 0.022 | 3.877 ± 2.938 |
| bin_elementwise_mul_2048x2048 | 0.615 ± 0.020 | **0.605 ± 0.021** | 4.398 ± 0.150 | 7.803 ± 0.093 | 12.124 ± 1.698 |
| bin_elementwise_mul_512x512 | 0.122 ± 0.004 | **0.120 ± 0.004** | 0.129 ± 0.003 | 0.386 ± 0.074 | 0.238 ± 0.429 |
| bin_matmul_1024 | 15.014 ± 0.148 | 13.899 ± 0.109 | **10.460 ± 0.086** | 27.376 ± 0.445 | 43.143 ± 5.588 |
| bin_matmul_256 | 0.285 ± 0.021 | **0.213 ± 0.013** | **0.213 ± 0.021** | 0.685 ± 0.066 | 0.601 ± 0.042 |
| bin_omeinsum_batched_matmul_8x8_batch_4 | 0.008 ± 0.000 | **0.007 ± 0.000** | 0.021 ± 0.000 | 0.109 ± 0.020 | 0.008 ± 0.001 |
| bin_omeinsum_high_d_12x12_contract_4_batch_4 | **0.027 ± 0.001** | 0.030 ± 0.001 | 0.091 ± 0.005 | 0.182 ± 0.023 | 0.029 ± 0.001 |
| bin_omeinsum_matmul_10x10 | 0.017 ± 0.001 | **0.011 ± 0.000** | 0.018 ± 0.001 | 0.071 ± 0.011 | 0.014 ± 0.001 |
| bin_outer_product_4096 | 16.793 ± 0.574 | 16.874 ± 0.480 | **14.053 ± 0.325** | 21.925 ± 0.192 | 261.632 ± 38.830 |
| bin_permuted_r4_abcd_dbef_acef_d32 | 12.289 ± 0.066 | **11.773 ± 0.062** | 14.274 ± 0.204 | 30.956 ± 1.855 | 35.654 ± 9.948 |
| gm_queen5_5_3.wcsp | **635.253 ± 8.317** | 767.807 ± 13.300 | 724.556 ± 11.433 | 1249.503 ± 15.162 | 2151.839 ± 89.275 |
| lm_batch_likelihood_brackets_4_4d | 11.292 ± 0.304 | 15.944 ± 0.148 | **9.955 ± 0.145** | 20.505 ± 0.953 | 29.041 ± 4.839 |
| lm_batch_likelihood_sentence_3_12d | 17.551 ± 0.217 | 62.430 ± 0.577 | **13.983 ± 0.154** | 44.108 ± 2.946 | 58.919 ± 60.991 |
| lm_batch_likelihood_sentence_4_4d | 10.453 ± 0.073 | 17.973 ± 0.269 | **10.183 ± 0.098** | 22.895 ± 2.346 | 28.743 ± 9.516 |
| nary_matmul_chain_64 | 0.045 ± 0.010 | 0.044 ± 0.001 | **0.038 ± 0.003** | 0.110 ± 0.015 | 0.052 ± 0.019 |
| str_matrix_chain_multiplication_100 | 5.303 ± 0.143 | 5.738 ± 0.155 | **4.377 ± 0.124** | 12.067 ± 0.586 | 13.733 ± 0.986 |
| str_mps_varying_inner_product_200 | **9.974 ± 0.124** | 10.783 ± 0.421 | 10.948 ± 0.587 | 27.800 ± 0.577 | 17.057 ± 2.080 |
| str_nw_mera_closed_120 | 418.794 ± 7.567 | **398.790 ± 8.982** | 418.481 ± 7.577 | 776.530 ± 14.945 | 666.987 ± 81.664 |
| str_nw_mera_open_26 | 351.436 ± 9.345 | 452.258 ± 5.413 | **327.932 ± 12.258** | 768.351 ± 14.076 | 831.723 ± 28.915 |
| tensornetwork_permutation_focus_step409_316 | **119.617 ± 1.520** | 142.905 ± 3.314 | 206.478 ± 4.146 | 338.959 ± 10.042 | 367.189 ± 26.332 |
| tensornetwork_permutation_light_415 | 137.218 ± 2.088 | **102.885 ± 1.779** | 201.336 ± 2.434 | 347.395 ± 9.366 | 354.793 ± 41.360 |
