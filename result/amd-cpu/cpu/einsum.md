# CPU Einsum Benchmark Results

- Target profile: `amd-cpu`
- tenferro-rs commit: `6ce8cc43bf5d78624d900c767fea7bc15be56bca`
- Benchmark commit: `d79c736657d53d562bbec2a04b2aef6ea6c3f845`

Generated from the explicit runs below; each section retains its own provenance and thread settings.

## Threads: 1

Source report: `data/results/amd-cpu/cpu/einsum/20261216_175144/report.md`.


- Suite: `cpu/einsum`
- Target profile: `amd-cpu`
- Suite file: `benchmarks/cpu/einsum.yaml`
- Run metadata: `data/results/amd-cpu/cpu/einsum/20261216_175144/run.yaml`
- Timestamp: `2026-12-16T17:51:44.683559+00:00`

Latest run: `./scripts/run_all.sh 1`.

This file is generated from one suite run under `data/results/amd-cpu/cpu/einsum/20261216_175144`.

- tenferro-rs commit: `6ce8cc43bf5d78624d900c767fea7bc15be56bca`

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

- `data/results/amd-cpu/cpu/einsum/20261216_175144/jax_cpu_t1_20261216_175144.log`
- `data/results/amd-cpu/cpu/einsum/20261216_175144/julia_omeinsum_t1_20261216_175144.log`
- `data/results/amd-cpu/cpu/einsum/20261216_175144/pytorch_cpu_t1_20261216_175144.log`
- `data/results/amd-cpu/cpu/einsum/20261216_175144/tenferro_eager_t1_20261216_175144.log`
- `data/results/amd-cpu/cpu/einsum/20261216_175144/tenferro_trace_t1_20261216_175144.log`

##### Strategy: opt_flops

Median ± IQR (ms). JULIA_NUM_THREADS=1, OMP_NUM_THREADS=1, RAYON_NUM_THREADS=1.

| Instance | tenferro-rs trace mode (ms) | tenferro-rs eager mode (ms) | PyTorch Python (ms) | JAX Python (XLA CPU dot) (ms) | OMEinsum.jl OpenBLAS (ms) |
|---|---:|---:|---:|---:|---:|
| bin_batched_matmul_b32_m128_n128_k128 | **1.082 ± 0.003** | 1.122 ± 0.028 | 3.120 ± 0.118 | 2.724 ± 0.038 | 6.083 ± 3.654 |
| bin_batched_matmul_b32_m64_n64_k64 | 0.147 ± 0.001 | **0.145 ± 0.008** | 0.412 ± 0.014 | 0.435 ± 0.011 | 0.366 ± 0.247 |
| bin_batched_outer_product_compact_j16_k16_o64_t64 | 0.449 ± 0.010 | 0.465 ± 0.017 | **0.097 ± 0.009** | 0.247 ± 0.012 | 0.492 ± 0.246 |
| bin_batched_outer_product_noncompact_j16_k16_o64_t64 | 0.589 ± 0.010 | 0.459 ± 0.009 | **0.094 ± 0.009** | 0.247 ± 0.018 | 4.222 ± 5.127 |
| bin_elementwise_mul_2048x2048 | **1.396 ± 0.040** | 1.471 ± 0.016 | 11.757 ± 0.123 | 13.934 ± 0.238 | 14.024 ± 4.992 |
| bin_elementwise_mul_512x512 | **0.053 ± 0.000** | 0.054 ± 0.004 | 0.074 ± 0.016 | 0.162 ± 0.017 | 0.086 ± 0.587 |
| bin_matmul_1024 | **16.970 ± 0.326** | 17.732 ± 0.127 | 43.268 ± 0.586 | 38.357 ± 0.174 | 39.861 ± 7.843 |
| bin_matmul_256 | 0.272 ± 0.009 | **0.268 ± 0.008** | 0.863 ± 0.025 | 0.707 ± 0.029 | 1.249 ± 2.118 |
| bin_omeinsum_batched_matmul_8x8_batch_4 | 0.005 ± 0.000 | **0.003 ± 0.000** | 0.014 ± 0.001 | 0.079 ± 0.012 | 0.008 ± 0.001 |
| bin_omeinsum_high_d_12x12_contract_4_batch_4 | 0.014 ± 0.000 | **0.012 ± 0.000** | 0.067 ± 0.001 | 0.133 ± 0.022 | 0.061 ± 0.012 |
| bin_omeinsum_matmul_10x10 | 0.006 ± 0.000 | **0.004 ± 0.000** | 0.014 ± 0.000 | 0.063 ± 0.011 | 0.014 ± 0.002 |
| bin_outer_product_4096 | 43.384 ± 0.617 | 46.696 ± 0.461 | **41.367 ± 0.549** | 43.188 ± 2.014 | 219.313 ± 40.605 |
| bin_permuted_r4_abcd_dbef_acef_d32 | **17.712 ± 0.058** | 18.643 ± 0.570 | 45.713 ± 2.742 | 39.549 ± 0.425 | 32.372 ± 7.683 |
| gm_queen5_5_3.wcsp | 4855.364 ± 152.890 | 4516.342 ± 179.194 | 5298.505 ± 128.519 | **4469.015 ± 110.333** | 7784.973 ± 223.381 |
| lm_batch_likelihood_brackets_4_4d | 13.553 ± 1.256 | 19.487 ± 0.461 | 18.710 ± 0.474 | **11.729 ± 12.870** | 23.896 ± 21.446 |
| lm_batch_likelihood_sentence_3_12d | **27.505 ± 1.327** | 54.427 ± 26.303 | 78.646 ± 1.081 | 70.665 ± 1.151 | 46.877 ± 8.056 |
| lm_batch_likelihood_sentence_4_4d | 14.715 ± 1.091 | 22.648 ± 0.812 | 20.414 ± 0.344 | **11.666 ± 0.337** | 18.869 ± 9.244 |
| nary_matmul_chain_64 | **0.016 ± 0.000** | **0.016 ± 0.002** | 0.038 ± 0.012 | 0.083 ± 0.004 | 0.031 ± 0.003 |
| str_matrix_chain_multiplication_100 | **4.658 ± 0.044** | 5.166 ± 0.136 | 10.764 ± 0.088 | 10.039 ± 0.138 | 10.522 ± 0.351 |
| str_mps_varying_inner_product_200 | **8.826 ± 0.271** | 9.276 ± 0.343 | 15.868 ± 0.134 | 16.126 ± 2.969 | 19.238 ± 1.432 |
| str_nw_mera_closed_120 | **638.483 ± 7.623** | 707.614 ± 56.379 | 1514.384 ± 24.777 | 1547.795 ± 13.291 | 1171.452 ± 71.715 |
| str_nw_mera_open_26 | **539.390 ± 8.458** | 844.608 ± 33.413 | 936.381 ± 28.593 | 1303.995 ± 27.545 | 1165.035 ± 38.054 |
| tensornetwork_permutation_focus_step409_316 | **194.113 ± 4.034** | 307.604 ± 14.217 | 653.227 ± 24.354 | 759.899 ± 232.226 | 440.423 ± 34.736 |
| tensornetwork_permutation_light_415 | **191.456 ± 2.635** | 228.715 ± 3.512 | 629.382 ± 10.363 | 921.766 ± 390.193 | 445.250 ± 28.202 |

##### Strategy: opt_size

Median ± IQR (ms). JULIA_NUM_THREADS=1, OMP_NUM_THREADS=1, RAYON_NUM_THREADS=1.

| Instance | tenferro-rs trace mode (ms) | tenferro-rs eager mode (ms) | PyTorch Python (ms) | JAX Python (XLA CPU dot) (ms) | OMEinsum.jl OpenBLAS (ms) |
|---|---:|---:|---:|---:|---:|
| bin_batched_matmul_b32_m128_n128_k128 | **1.082 ± 0.003** | 1.122 ± 0.028 | 3.120 ± 0.118 | 2.724 ± 0.038 | 6.083 ± 3.654 |
| bin_batched_matmul_b32_m64_n64_k64 | 0.147 ± 0.001 | **0.145 ± 0.008** | 0.412 ± 0.014 | 0.435 ± 0.011 | 0.366 ± 0.247 |
| bin_batched_outer_product_compact_j16_k16_o64_t64 | 0.449 ± 0.010 | 0.465 ± 0.017 | **0.097 ± 0.009** | 0.247 ± 0.012 | 0.492 ± 0.246 |
| bin_batched_outer_product_noncompact_j16_k16_o64_t64 | 0.589 ± 0.010 | 0.459 ± 0.009 | **0.094 ± 0.009** | 0.247 ± 0.018 | 4.222 ± 5.127 |
| bin_elementwise_mul_2048x2048 | **1.396 ± 0.040** | 1.471 ± 0.016 | 11.757 ± 0.123 | 13.934 ± 0.238 | 14.024 ± 4.992 |
| bin_elementwise_mul_512x512 | **0.053 ± 0.000** | 0.054 ± 0.004 | 0.074 ± 0.016 | 0.162 ± 0.017 | 0.086 ± 0.587 |
| bin_matmul_1024 | **16.970 ± 0.326** | 17.732 ± 0.127 | 43.268 ± 0.586 | 38.357 ± 0.174 | 39.861 ± 7.843 |
| bin_matmul_256 | 0.272 ± 0.009 | **0.268 ± 0.008** | 0.863 ± 0.025 | 0.707 ± 0.029 | 1.249 ± 2.118 |
| bin_omeinsum_batched_matmul_8x8_batch_4 | 0.005 ± 0.000 | **0.003 ± 0.000** | 0.014 ± 0.001 | 0.079 ± 0.012 | 0.008 ± 0.001 |
| bin_omeinsum_high_d_12x12_contract_4_batch_4 | 0.014 ± 0.000 | **0.012 ± 0.000** | 0.067 ± 0.001 | 0.133 ± 0.022 | 0.061 ± 0.012 |
| bin_omeinsum_matmul_10x10 | 0.006 ± 0.000 | **0.004 ± 0.000** | 0.014 ± 0.000 | 0.063 ± 0.011 | 0.014 ± 0.002 |
| bin_outer_product_4096 | 43.384 ± 0.617 | 46.696 ± 0.461 | **41.367 ± 0.549** | 43.188 ± 2.014 | 219.313 ± 40.605 |
| bin_permuted_r4_abcd_dbef_acef_d32 | **17.712 ± 0.058** | 18.643 ± 0.570 | 45.713 ± 2.742 | 39.549 ± 0.425 | 32.372 ± 7.683 |
| gm_queen5_5_3.wcsp | **1344.290 ± 36.044** | 1584.242 ± 48.267 | 1968.247 ± 57.430 | 1630.652 ± 29.357 | 2584.730 ± 68.714 |
| lm_batch_likelihood_brackets_4_4d | 14.619 ± 0.993 | 18.056 ± 0.166 | 19.916 ± 0.229 | **10.130 ± 0.871** | 18.520 ± 20.141 |
| lm_batch_likelihood_sentence_3_12d | **33.407 ± 1.191** | 73.775 ± 1.402 | 45.923 ± 0.549 | 69.704 ± 2.074 | 81.716 ± 40.327 |
| lm_batch_likelihood_sentence_4_4d | 13.270 ± 0.805 | 21.053 ± 0.325 | 20.841 ± 2.995 | **10.295 ± 0.145** | 17.612 ± 41.100 |
| nary_matmul_chain_64 | **0.016 ± 0.000** | **0.016 ± 0.002** | 0.038 ± 0.012 | 0.083 ± 0.004 | 0.031 ± 0.003 |
| str_matrix_chain_multiplication_100 | **5.361 ± 0.118** | 5.425 ± 0.059 | 10.711 ± 0.138 | 9.673 ± 0.086 | 10.584 ± 0.746 |
| str_mps_varying_inner_product_200 | **10.023 ± 0.384** | 11.462 ± 0.172 | 14.050 ± 0.119 | 14.417 ± 0.602 | 16.608 ± 1.129 |
| str_nw_mera_closed_120 | 613.133 ± 6.440 | **571.445 ± 8.170** | 1176.946 ± 25.035 | 1262.214 ± 49.697 | 969.417 ± 30.173 |
| str_nw_mera_open_26 | **564.865 ± 11.964** | 820.729 ± 23.406 | 943.512 ± 25.794 | 1351.519 ± 42.885 | 1130.652 ± 44.538 |
| tensornetwork_permutation_focus_step409_316 | **194.113 ± 4.034** | 307.604 ± 14.217 | 653.227 ± 24.354 | 759.899 ± 232.226 | 440.423 ± 34.736 |
| tensornetwork_permutation_light_415 | **191.456 ± 2.635** | 228.715 ± 3.512 | 629.382 ± 10.363 | 921.766 ± 390.193 | 445.250 ± 28.202 |

## Threads: 4

Source report: `data/results/amd-cpu/cpu/einsum/20261216_182113/report.md`.


- Suite: `cpu/einsum`
- Target profile: `amd-cpu`
- Suite file: `benchmarks/cpu/einsum.yaml`
- Run metadata: `data/results/amd-cpu/cpu/einsum/20261216_182113/run.yaml`
- Timestamp: `2026-12-16T18:21:13.580503+00:00`

Latest run: `./scripts/run_all.sh 4`.

This file is generated from one suite run under `data/results/amd-cpu/cpu/einsum/20261216_182113`.

- tenferro-rs commit: `6ce8cc43bf5d78624d900c767fea7bc15be56bca`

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

- `data/results/amd-cpu/cpu/einsum/20261216_182113/jax_cpu_t4_20261216_182113.log`
- `data/results/amd-cpu/cpu/einsum/20261216_182113/julia_omeinsum_t4_20261216_182113.log`
- `data/results/amd-cpu/cpu/einsum/20261216_182113/pytorch_cpu_t4_20261216_182113.log`
- `data/results/amd-cpu/cpu/einsum/20261216_182113/tenferro_eager_t4_20261216_182113.log`
- `data/results/amd-cpu/cpu/einsum/20261216_182113/tenferro_trace_t4_20261216_182113.log`

##### Strategy: opt_flops

Median ± IQR (ms). JULIA_NUM_THREADS=4, OMP_NUM_THREADS=4, RAYON_NUM_THREADS=4.

| Instance | tenferro-rs trace mode (ms) | tenferro-rs eager mode (ms) | PyTorch Python (ms) | JAX Python (XLA CPU dot) (ms) | OMEinsum.jl OpenBLAS (ms) |
|---|---:|---:|---:|---:|---:|
| bin_batched_matmul_b32_m128_n128_k128 | 0.613 ± 0.006 | **0.601 ± 0.012** | 1.613 ± 2.618 | 1.693 ± 0.499 | 8.321 ± 8.071 |
| bin_batched_matmul_b32_m64_n64_k64 | 0.107 ± 0.000 | **0.102 ± 0.001** | 0.223 ± 0.004 | 0.428 ± 0.013 | 0.475 ± 1.318 |
| bin_batched_outer_product_compact_j16_k16_o64_t64 | 0.210 ± 0.003 | 0.208 ± 0.010 | **0.071 ± 0.007** | 0.233 ± 0.178 | 2.630 ± 1.301 |
| bin_batched_outer_product_noncompact_j16_k16_o64_t64 | 0.176 ± 0.011 | 0.206 ± 0.003 | **0.072 ± 0.006** | 0.210 ± 0.021 | 4.567 ± 3.225 |
| bin_elementwise_mul_2048x2048 | 0.584 ± 0.037 | **0.537 ± 0.037** | 4.281 ± 0.187 | 8.248 ± 0.120 | 13.536 ± 0.535 |
| bin_elementwise_mul_512x512 | 0.053 ± 0.001 | **0.045 ± 0.004** | 0.073 ± 0.009 | 0.175 ± 0.030 | 0.083 ± 0.570 |
| bin_matmul_1024 | **10.000 ± 0.295** | 10.301 ± 2.360 | 26.911 ± 0.544 | 19.074 ± 0.373 | 32.076 ± 9.248 |
| bin_matmul_256 | 0.150 ± 0.003 | **0.146 ± 0.001** | 0.598 ± 0.032 | 0.444 ± 0.056 | 1.022 ± 0.582 |
| bin_omeinsum_batched_matmul_8x8_batch_4 | 0.008 ± 0.000 | **0.005 ± 0.000** | 0.021 ± 0.001 | 0.222 ± 0.243 | 0.008 ± 0.002 |
| bin_omeinsum_high_d_12x12_contract_4_batch_4 | 0.024 ± 0.001 | **0.023 ± 0.001** | 0.100 ± 0.002 | 0.123 ± 0.020 | 0.028 ± 0.002 |
| bin_omeinsum_matmul_10x10 | 0.016 ± 0.000 | **0.013 ± 0.000** | 0.020 ± 0.001 | 0.050 ± 0.010 | **0.013 ± 0.001** |
| bin_outer_product_4096 | 14.428 ± 0.371 | 14.058 ± 0.319 | **13.092 ± 0.190** | 22.563 ± 1.004 | 206.448 ± 31.135 |
| bin_permuted_r4_abcd_dbef_acef_d32 | 9.402 ± 0.114 | **8.835 ± 0.468** | 22.742 ± 0.280 | 22.534 ± 4.346 | 29.116 ± 12.778 |
| gm_queen5_5_3.wcsp | 2407.663 ± 42.032 | 2572.896 ± 83.566 | **2296.388 ± 51.882** | 2869.943 ± 80.371 | 7133.143 ± 211.767 |
| lm_batch_likelihood_brackets_4_4d | **7.968 ± 0.616** | 11.619 ± 0.473 | 9.692 ± 0.371 | 14.972 ± 0.611 | 24.536 ± 13.737 |
| lm_batch_likelihood_sentence_3_12d | **13.136 ± 0.861** | 31.973 ± 9.209 | 44.954 ± 1.454 | 32.142 ± 6.650 | 49.243 ± 19.630 |
| lm_batch_likelihood_sentence_4_4d | **8.719 ± 0.762** | 12.433 ± 0.351 | 10.871 ± 1.601 | 14.365 ± 0.730 | 24.280 ± 15.116 |
| nary_matmul_chain_64 | **0.025 ± 0.001** | 0.027 ± 0.000 | 0.041 ± 0.003 | 0.102 ± 0.005 | 0.038 ± 0.005 |
| str_matrix_chain_multiplication_100 | **2.636 ± 0.049** | 3.503 ± 0.191 | 6.979 ± 0.761 | 9.567 ± 0.408 | 9.034 ± 19.217 |
| str_mps_varying_inner_product_200 | **6.879 ± 0.413** | 9.041 ± 0.255 | 15.005 ± 0.909 | 18.418 ± 0.296 | 17.838 ± 1.581 |
| str_nw_mera_closed_120 | **319.457 ± 4.404** | 356.514 ± 18.719 | 711.173 ± 16.529 | 705.493 ± 31.482 | 843.653 ± 31.820 |
| str_nw_mera_open_26 | **313.814 ± 10.468** | 389.876 ± 5.465 | 449.014 ± 20.528 | 602.111 ± 21.487 | 924.669 ± 32.986 |
| tensornetwork_permutation_focus_step409_316 | **114.834 ± 0.864** | 135.704 ± 2.429 | 259.843 ± 15.626 | 312.497 ± 18.278 | 380.135 ± 33.589 |
| tensornetwork_permutation_light_415 | 130.605 ± 3.232 | **95.018 ± 1.609** | 253.454 ± 15.783 | 330.343 ± 46.453 | 371.379 ± 64.002 |

##### Strategy: opt_size

Median ± IQR (ms). JULIA_NUM_THREADS=4, OMP_NUM_THREADS=4, RAYON_NUM_THREADS=4.

| Instance | tenferro-rs trace mode (ms) | tenferro-rs eager mode (ms) | PyTorch Python (ms) | JAX Python (XLA CPU dot) (ms) | OMEinsum.jl OpenBLAS (ms) |
|---|---:|---:|---:|---:|---:|
| bin_batched_matmul_b32_m128_n128_k128 | 0.613 ± 0.006 | **0.601 ± 0.012** | 1.613 ± 2.618 | 1.693 ± 0.499 | 8.321 ± 8.071 |
| bin_batched_matmul_b32_m64_n64_k64 | 0.107 ± 0.000 | **0.102 ± 0.001** | 0.223 ± 0.004 | 0.428 ± 0.013 | 0.475 ± 1.318 |
| bin_batched_outer_product_compact_j16_k16_o64_t64 | 0.210 ± 0.003 | 0.208 ± 0.010 | **0.071 ± 0.007** | 0.233 ± 0.178 | 2.630 ± 1.301 |
| bin_batched_outer_product_noncompact_j16_k16_o64_t64 | 0.176 ± 0.011 | 0.206 ± 0.003 | **0.072 ± 0.006** | 0.210 ± 0.021 | 4.567 ± 3.225 |
| bin_elementwise_mul_2048x2048 | 0.584 ± 0.037 | **0.537 ± 0.037** | 4.281 ± 0.187 | 8.248 ± 0.120 | 13.536 ± 0.535 |
| bin_elementwise_mul_512x512 | 0.053 ± 0.001 | **0.045 ± 0.004** | 0.073 ± 0.009 | 0.175 ± 0.030 | 0.083 ± 0.570 |
| bin_matmul_1024 | **10.000 ± 0.295** | 10.301 ± 2.360 | 26.911 ± 0.544 | 19.074 ± 0.373 | 32.076 ± 9.248 |
| bin_matmul_256 | 0.150 ± 0.003 | **0.146 ± 0.001** | 0.598 ± 0.032 | 0.444 ± 0.056 | 1.022 ± 0.582 |
| bin_omeinsum_batched_matmul_8x8_batch_4 | 0.008 ± 0.000 | **0.005 ± 0.000** | 0.021 ± 0.001 | 0.222 ± 0.243 | 0.008 ± 0.002 |
| bin_omeinsum_high_d_12x12_contract_4_batch_4 | 0.024 ± 0.001 | **0.023 ± 0.001** | 0.100 ± 0.002 | 0.123 ± 0.020 | 0.028 ± 0.002 |
| bin_omeinsum_matmul_10x10 | 0.016 ± 0.000 | **0.013 ± 0.000** | 0.020 ± 0.001 | 0.050 ± 0.010 | **0.013 ± 0.001** |
| bin_outer_product_4096 | 14.428 ± 0.371 | 14.058 ± 0.319 | **13.092 ± 0.190** | 22.563 ± 1.004 | 206.448 ± 31.135 |
| bin_permuted_r4_abcd_dbef_acef_d32 | 9.402 ± 0.114 | **8.835 ± 0.468** | 22.742 ± 0.280 | 22.534 ± 4.346 | 29.116 ± 12.778 |
| gm_queen5_5_3.wcsp | **619.013 ± 13.952** | 696.513 ± 24.203 | 921.467 ± 21.629 | 1104.112 ± 41.787 | 2464.528 ± 128.484 |
| lm_batch_likelihood_brackets_4_4d | **8.234 ± 0.273** | 11.781 ± 0.321 | 10.798 ± 1.259 | 14.056 ± 1.030 | 24.239 ± 6.977 |
| lm_batch_likelihood_sentence_3_12d | **15.584 ± 0.560** | 37.966 ± 1.832 | 25.297 ± 0.925 | 34.898 ± 10.807 | 57.200 ± 50.490 |
| lm_batch_likelihood_sentence_4_4d | **7.687 ± 0.212** | 12.608 ± 0.635 | 10.763 ± 0.321 | 13.456 ± 1.189 | 24.978 ± 29.226 |
| nary_matmul_chain_64 | **0.025 ± 0.001** | 0.027 ± 0.000 | 0.041 ± 0.003 | 0.102 ± 0.005 | 0.038 ± 0.005 |
| str_matrix_chain_multiplication_100 | **2.859 ± 0.205** | 3.977 ± 0.227 | 6.512 ± 0.062 | 9.017 ± 0.475 | 12.324 ± 6.921 |
| str_mps_varying_inner_product_200 | **9.298 ± 0.248** | 11.531 ± 0.294 | 14.925 ± 0.221 | 17.144 ± 0.424 | 16.312 ± 5.299 |
| str_nw_mera_closed_120 | 350.506 ± 8.870 | **320.078 ± 12.705** | 588.263 ± 38.813 | 570.080 ± 24.198 | 642.398 ± 94.597 |
| str_nw_mera_open_26 | **314.877 ± 3.669** | 407.508 ± 16.915 | 440.573 ± 7.359 | 621.047 ± 28.385 | 874.481 ± 97.999 |
| tensornetwork_permutation_focus_step409_316 | **114.834 ± 0.864** | 135.704 ± 2.429 | 259.843 ± 15.626 | 312.497 ± 18.278 | 380.135 ± 33.589 |
| tensornetwork_permutation_light_415 | 130.605 ± 3.232 | **95.018 ± 1.609** | 253.454 ± 15.783 | 330.343 ± 46.453 | 371.379 ± 64.002 |
