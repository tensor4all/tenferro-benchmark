# CPU Einsum Benchmark Results

- Target profile: `amd-cpu`
- tenferro-rs commit: `99666418ed3522d8b4369101ccf3826fdb006a39`
- Benchmark commit: `6e6851d0da6a3e7654af4a07ca83da778bb94ee8`

Generated from the explicit runs below; each section retains its own provenance and thread settings.

## Threads: 1

Source report: `data/results/amd-cpu/cpu/einsum/20270101_175208/report.md`.


- Suite: `cpu/einsum`
- Target profile: `amd-cpu`
- Suite file: `benchmarks/cpu/einsum.yaml`
- Run metadata: `data/results/amd-cpu/cpu/einsum/20270101_175208/run.yaml`
- Timestamp: `2027-01-01T17:52:08.588631+00:00`

Latest run: `./scripts/run_all.sh 1`.

This file is generated from one suite run under `data/results/amd-cpu/cpu/einsum/20270101_175208`.

- tenferro-rs commit: `99666418ed3522d8b4369101ccf3826fdb006a39`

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

- `data/results/amd-cpu/cpu/einsum/20270101_175208/jax_cpu_t1_20270101_175208.log`
- `data/results/amd-cpu/cpu/einsum/20270101_175208/julia_omeinsum_t1_20270101_175208.log`
- `data/results/amd-cpu/cpu/einsum/20270101_175208/pytorch_cpu_t1_20270101_175208.log`
- `data/results/amd-cpu/cpu/einsum/20270101_175208/tenferro_eager_t1_20270101_175208.log`
- `data/results/amd-cpu/cpu/einsum/20270101_175208/tenferro_trace_t1_20270101_175208.log`

##### Strategy: opt_flops

Median ± IQR (ms). JULIA_NUM_THREADS=1, OMP_NUM_THREADS=1, RAYON_NUM_THREADS=1.

| Instance | tenferro-rs trace mode (ms) | tenferro-rs eager mode (ms) | PyTorch Python (ms) | JAX Python (XLA CPU dot) (ms) | OMEinsum.jl OpenBLAS (ms) |
|---|---:|---:|---:|---:|---:|
| bin_batched_matmul_b32_m128_n128_k128 | 1.042 ± 0.006 | **1.030 ± 0.002** | 2.523 ± 0.010 | 2.290 ± 0.018 | 5.956 ± 3.447 |
| bin_batched_matmul_b32_m64_n64_k64 | 0.140 ± 0.001 | **0.137 ± 0.001** | 0.375 ± 0.008 | 0.395 ± 0.013 | 0.347 ± 0.068 |
| bin_batched_outer_product_compact_j16_k16_o64_t64 | 0.401 ± 0.007 | 0.436 ± 0.007 | **0.081 ± 0.001** | 0.228 ± 0.012 | 0.428 ± 0.201 |
| bin_batched_outer_product_noncompact_j16_k16_o64_t64 | 0.574 ± 0.015 | 0.401 ± 0.009 | **0.081 ± 0.001** | 0.226 ± 0.011 | 4.086 ± 4.555 |
| bin_elementwise_mul_2048x2048 | 1.194 ± 0.042 | **1.171 ± 0.043** | 11.429 ± 0.130 | 13.031 ± 0.379 | 13.022 ± 4.826 |
| bin_elementwise_mul_512x512 | **0.053 ± 0.005** | 0.058 ± 0.005 | 0.065 ± 0.015 | 0.147 ± 0.020 | 0.084 ± 0.579 |
| bin_matmul_1024 | **15.812 ± 0.118** | 15.817 ± 0.425 | 41.550 ± 2.116 | 34.718 ± 2.544 | 33.604 ± 6.098 |
| bin_matmul_256 | 0.272 ± 0.008 | **0.250 ± 0.005** | 0.840 ± 0.005 | 0.639 ± 0.015 | 0.520 ± 0.022 |
| bin_omeinsum_batched_matmul_8x8_batch_4 | 0.007 ± 0.000 | **0.003 ± 0.001** | 0.014 ± 0.001 | 0.076 ± 0.006 | 0.007 ± 0.001 |
| bin_omeinsum_high_d_12x12_contract_4_batch_4 | 0.017 ± 0.000 | **0.012 ± 0.000** | 0.065 ± 0.001 | 0.107 ± 0.013 | 0.025 ± 0.019 |
| bin_omeinsum_matmul_10x10 | 0.009 ± 0.000 | **0.003 ± 0.000** | 0.013 ± 0.000 | 0.047 ± 0.008 | 0.012 ± 0.001 |
| bin_outer_product_4096 | 42.862 ± 1.275 | 41.370 ± 0.944 | **38.523 ± 0.749** | 40.769 ± 1.809 | 253.925 ± 92.675 |
| bin_permuted_r4_abcd_dbef_acef_d32 | **17.500 ± 0.232** | 17.650 ± 0.362 | 41.186 ± 1.723 | 37.562 ± 1.285 | 32.529 ± 6.297 |
| gm_queen5_5_3.wcsp | 4617.640 ± 82.856 | 4091.217 ± 83.867 | 4975.538 ± 125.522 | **4058.914 ± 36.861** | 7060.958 ± 273.463 |
| lm_batch_likelihood_brackets_4_4d | 11.711 ± 0.116 | 17.635 ± 0.156 | 16.921 ± 0.571 | **7.938 ± 1.386** | 12.944 ± 11.010 |
| lm_batch_likelihood_sentence_3_12d | **23.051 ± 0.462** | 37.850 ± 3.362 | 42.443 ± 6.648 | 59.008 ± 2.536 | 40.649 ± 7.549 |
| lm_batch_likelihood_sentence_4_4d | 13.206 ± 0.638 | 19.405 ± 0.502 | 18.931 ± 0.551 | **9.387 ± 0.466** | 18.579 ± 6.545 |
| nary_matmul_chain_64 | 0.016 ± 0.000 | **0.014 ± 0.002** | 0.036 ± 0.010 | 0.095 ± 0.004 | 0.030 ± 0.047 |
| str_matrix_chain_multiplication_100 | **4.086 ± 0.053** | 4.440 ± 0.040 | 10.226 ± 0.176 | 9.353 ± 0.961 | 9.783 ± 2.359 |
| str_mps_varying_inner_product_200 | **6.418 ± 0.098** | 8.206 ± 0.209 | 13.875 ± 0.238 | 14.579 ± 2.929 | 16.477 ± 1.684 |
| str_nw_mera_closed_120 | **589.687 ± 6.633** | 638.794 ± 5.462 | 1349.964 ± 8.608 | 1457.897 ± 26.342 | 1091.547 ± 44.010 |
| str_nw_mera_open_26 | **501.286 ± 18.725** | 721.073 ± 9.180 | 857.162 ± 6.602 | 1221.582 ± 20.655 | 1059.190 ± 25.322 |
| tensornetwork_permutation_focus_step409_316 | **186.237 ± 3.863** | 267.071 ± 2.149 | 594.025 ± 5.953 | 444.792 ± 8.771 | 377.129 ± 107.255 |
| tensornetwork_permutation_light_415 | **178.729 ± 3.855** | 211.910 ± 1.921 | 573.319 ± 5.025 | 473.262 ± 20.061 | 393.509 ± 8.867 |

##### Strategy: opt_size

Median ± IQR (ms). JULIA_NUM_THREADS=1, OMP_NUM_THREADS=1, RAYON_NUM_THREADS=1.

| Instance | tenferro-rs trace mode (ms) | tenferro-rs eager mode (ms) | PyTorch Python (ms) | JAX Python (XLA CPU dot) (ms) | OMEinsum.jl OpenBLAS (ms) |
|---|---:|---:|---:|---:|---:|
| bin_batched_matmul_b32_m128_n128_k128 | 1.042 ± 0.006 | **1.030 ± 0.002** | 2.523 ± 0.010 | 2.290 ± 0.018 | 5.956 ± 3.447 |
| bin_batched_matmul_b32_m64_n64_k64 | 0.140 ± 0.001 | **0.137 ± 0.001** | 0.375 ± 0.008 | 0.395 ± 0.013 | 0.347 ± 0.068 |
| bin_batched_outer_product_compact_j16_k16_o64_t64 | 0.401 ± 0.007 | 0.436 ± 0.007 | **0.081 ± 0.001** | 0.228 ± 0.012 | 0.428 ± 0.201 |
| bin_batched_outer_product_noncompact_j16_k16_o64_t64 | 0.574 ± 0.015 | 0.401 ± 0.009 | **0.081 ± 0.001** | 0.226 ± 0.011 | 4.086 ± 4.555 |
| bin_elementwise_mul_2048x2048 | 1.194 ± 0.042 | **1.171 ± 0.043** | 11.429 ± 0.130 | 13.031 ± 0.379 | 13.022 ± 4.826 |
| bin_elementwise_mul_512x512 | **0.053 ± 0.005** | 0.058 ± 0.005 | 0.065 ± 0.015 | 0.147 ± 0.020 | 0.084 ± 0.579 |
| bin_matmul_1024 | **15.812 ± 0.118** | 15.817 ± 0.425 | 41.550 ± 2.116 | 34.718 ± 2.544 | 33.604 ± 6.098 |
| bin_matmul_256 | 0.272 ± 0.008 | **0.250 ± 0.005** | 0.840 ± 0.005 | 0.639 ± 0.015 | 0.520 ± 0.022 |
| bin_omeinsum_batched_matmul_8x8_batch_4 | 0.007 ± 0.000 | **0.003 ± 0.001** | 0.014 ± 0.001 | 0.076 ± 0.006 | 0.007 ± 0.001 |
| bin_omeinsum_high_d_12x12_contract_4_batch_4 | 0.017 ± 0.000 | **0.012 ± 0.000** | 0.065 ± 0.001 | 0.107 ± 0.013 | 0.025 ± 0.019 |
| bin_omeinsum_matmul_10x10 | 0.009 ± 0.000 | **0.003 ± 0.000** | 0.013 ± 0.000 | 0.047 ± 0.008 | 0.012 ± 0.001 |
| bin_outer_product_4096 | 42.862 ± 1.275 | 41.370 ± 0.944 | **38.523 ± 0.749** | 40.769 ± 1.809 | 253.925 ± 92.675 |
| bin_permuted_r4_abcd_dbef_acef_d32 | **17.500 ± 0.232** | 17.650 ± 0.362 | 41.186 ± 1.723 | 37.562 ± 1.285 | 32.529 ± 6.297 |
| gm_queen5_5_3.wcsp | **1254.950 ± 32.235** | 1478.928 ± 18.078 | 1872.022 ± 11.400 | 1511.813 ± 55.463 | 2379.279 ± 35.119 |
| lm_batch_likelihood_brackets_4_4d | 13.211 ± 0.142 | 17.006 ± 0.350 | 17.909 ± 0.073 | **8.658 ± 0.327** | 15.801 ± 17.333 |
| lm_batch_likelihood_sentence_3_12d | **28.661 ± 1.031** | 50.870 ± 2.091 | 41.583 ± 0.426 | 61.480 ± 1.331 | 52.999 ± 42.473 |
| lm_batch_likelihood_sentence_4_4d | 11.926 ± 0.084 | 18.497 ± 0.210 | 18.891 ± 0.097 | **8.704 ± 0.051** | 15.350 ± 8.369 |
| nary_matmul_chain_64 | 0.016 ± 0.000 | **0.014 ± 0.002** | 0.036 ± 0.010 | 0.095 ± 0.004 | 0.030 ± 0.047 |
| str_matrix_chain_multiplication_100 | **4.641 ± 0.082** | 4.898 ± 0.040 | 9.969 ± 0.060 | 9.085 ± 0.073 | 10.220 ± 1.028 |
| str_mps_varying_inner_product_200 | **8.703 ± 0.251** | 9.389 ± 0.238 | 12.770 ± 0.111 | 12.928 ± 0.250 | 15.714 ± 9.101 |
| str_nw_mera_closed_120 | 562.028 ± 7.706 | **520.590 ± 8.931** | 1065.914 ± 12.614 | 1162.151 ± 28.778 | 888.114 ± 48.374 |
| str_nw_mera_open_26 | **511.401 ± 9.147** | 731.928 ± 28.984 | 864.103 ± 6.992 | 1249.318 ± 30.801 | 1007.328 ± 31.773 |
| tensornetwork_permutation_focus_step409_316 | **186.237 ± 3.863** | 267.071 ± 2.149 | 594.025 ± 5.953 | 444.792 ± 8.771 | 377.129 ± 107.255 |
| tensornetwork_permutation_light_415 | **178.729 ± 3.855** | 211.910 ± 1.921 | 573.319 ± 5.025 | 473.262 ± 20.061 | 393.509 ± 8.867 |

## Threads: 4

Source report: `data/results/amd-cpu/cpu/einsum/20270101_182026/report.md`.


- Suite: `cpu/einsum`
- Target profile: `amd-cpu`
- Suite file: `benchmarks/cpu/einsum.yaml`
- Run metadata: `data/results/amd-cpu/cpu/einsum/20270101_182026/run.yaml`
- Timestamp: `2027-01-01T18:20:26.582352+00:00`

Latest run: `./scripts/run_all.sh 4`.

This file is generated from one suite run under `data/results/amd-cpu/cpu/einsum/20270101_182026`.

- tenferro-rs commit: `99666418ed3522d8b4369101ccf3826fdb006a39`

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

- `data/results/amd-cpu/cpu/einsum/20270101_182026/jax_cpu_t4_20270101_182026.log`
- `data/results/amd-cpu/cpu/einsum/20270101_182026/julia_omeinsum_t4_20270101_182026.log`
- `data/results/amd-cpu/cpu/einsum/20270101_182026/pytorch_cpu_t4_20270101_182026.log`
- `data/results/amd-cpu/cpu/einsum/20270101_182026/tenferro_eager_t4_20270101_182026.log`
- `data/results/amd-cpu/cpu/einsum/20270101_182026/tenferro_trace_t4_20270101_182026.log`

##### Strategy: opt_flops

Median ± IQR (ms). JULIA_NUM_THREADS=4, OMP_NUM_THREADS=4, RAYON_NUM_THREADS=4.

| Instance | tenferro-rs trace mode (ms) | tenferro-rs eager mode (ms) | PyTorch Python (ms) | JAX Python (XLA CPU dot) (ms) | OMEinsum.jl OpenBLAS (ms) |
|---|---:|---:|---:|---:|---:|
| bin_batched_matmul_b32_m128_n128_k128 | 0.615 ± 0.011 | **0.588 ± 0.014** | 1.269 ± 1.677 | 1.496 ± 0.401 | 7.854 ± 4.894 |
| bin_batched_matmul_b32_m64_n64_k64 | 0.121 ± 0.019 | **0.101 ± 0.000** | 0.203 ± 0.001 | 0.396 ± 0.010 | 0.296 ± 0.237 |
| bin_batched_outer_product_compact_j16_k16_o64_t64 | 0.207 ± 0.018 | 0.198 ± 0.003 | **0.060 ± 0.001** | 0.263 ± 0.020 | 0.471 ± 0.957 |
| bin_batched_outer_product_noncompact_j16_k16_o64_t64 | 0.171 ± 0.009 | 0.195 ± 0.004 | **0.060 ± 0.002** | 0.272 ± 0.196 | 3.384 ± 3.773 |
| bin_elementwise_mul_2048x2048 | 0.536 ± 0.019 | **0.485 ± 0.026** | 3.826 ± 0.257 | 7.506 ± 0.280 | 12.974 ± 0.471 |
| bin_elementwise_mul_512x512 | 0.048 ± 0.001 | **0.041 ± 0.001** | 0.047 ± 0.009 | 0.146 ± 0.022 | 0.076 ± 0.018 |
| bin_matmul_1024 | **9.574 ± 0.031** | 9.596 ± 0.069 | 23.839 ± 0.076 | 17.510 ± 0.539 | 25.285 ± 5.818 |
| bin_matmul_256 | 0.156 ± 0.014 | **0.145 ± 0.001** | 0.546 ± 0.010 | 0.401 ± 0.068 | 0.434 ± 0.342 |
| bin_omeinsum_batched_matmul_8x8_batch_4 | 0.009 ± 0.000 | **0.004 ± 0.000** | 0.019 ± 0.002 | 0.075 ± 0.007 | 0.007 ± 0.001 |
| bin_omeinsum_high_d_12x12_contract_4_batch_4 | 0.035 ± 0.000 | **0.029 ± 0.000** | 0.093 ± 0.001 | 0.109 ± 0.013 | 0.046 ± 0.017 |
| bin_omeinsum_matmul_10x10 | 0.019 ± 0.000 | **0.013 ± 0.000** | 0.019 ± 0.000 | 0.046 ± 0.009 | **0.013 ± 0.002** |
| bin_outer_product_4096 | 14.374 ± 0.902 | 14.185 ± 0.561 | **11.435 ± 0.165** | 20.904 ± 0.799 | 192.814 ± 27.698 |
| bin_permuted_r4_abcd_dbef_acef_d32 | 9.041 ± 0.065 | **8.993 ± 0.100** | 20.549 ± 0.445 | 19.085 ± 1.247 | 19.145 ± 4.137 |
| gm_queen5_5_3.wcsp | 2264.725 ± 44.417 | 2475.872 ± 72.132 | **2101.243 ± 34.153** | 2660.329 ± 33.090 | 6563.548 ± 136.777 |
| lm_batch_likelihood_brackets_4_4d | **7.352 ± 0.102** | 11.011 ± 0.158 | 8.084 ± 0.090 | 13.120 ± 0.666 | 15.876 ± 5.370 |
| lm_batch_likelihood_sentence_3_12d | **12.055 ± 0.195** | 19.554 ± 0.825 | 21.638 ± 0.227 | 25.873 ± 1.557 | 36.033 ± 3.502 |
| lm_batch_likelihood_sentence_4_4d | **8.073 ± 0.139** | 11.634 ± 0.326 | 9.089 ± 0.228 | 13.128 ± 0.418 | 16.632 ± 6.042 |
| nary_matmul_chain_64 | **0.025 ± 0.000** | **0.025 ± 0.000** | 0.041 ± 0.001 | 0.100 ± 0.006 | 0.045 ± 0.025 |
| str_matrix_chain_multiplication_100 | **2.406 ± 0.075** | 3.596 ± 0.052 | 5.783 ± 0.115 | 8.660 ± 1.536 | 10.456 ± 1.194 |
| str_mps_varying_inner_product_200 | **5.755 ± 0.095** | 8.578 ± 0.208 | 12.548 ± 0.277 | 16.618 ± 0.231 | 16.596 ± 1.545 |
| str_nw_mera_closed_120 | **301.471 ± 10.003** | 329.911 ± 15.214 | 663.982 ± 9.659 | 658.036 ± 38.445 | 803.586 ± 46.922 |
| str_nw_mera_open_26 | **300.175 ± 1.380** | 349.474 ± 11.158 | 411.299 ± 20.064 | 567.346 ± 19.558 | 876.697 ± 36.571 |
| tensornetwork_permutation_focus_step409_316 | **110.386 ± 3.282** | 135.061 ± 3.272 | 241.534 ± 9.288 | 270.651 ± 7.031 | 354.501 ± 23.715 |
| tensornetwork_permutation_light_415 | 123.028 ± 3.339 | **93.691 ± 2.161** | 235.498 ± 7.245 | 271.895 ± 27.493 | 350.377 ± 42.806 |

##### Strategy: opt_size

Median ± IQR (ms). JULIA_NUM_THREADS=4, OMP_NUM_THREADS=4, RAYON_NUM_THREADS=4.

| Instance | tenferro-rs trace mode (ms) | tenferro-rs eager mode (ms) | PyTorch Python (ms) | JAX Python (XLA CPU dot) (ms) | OMEinsum.jl OpenBLAS (ms) |
|---|---:|---:|---:|---:|---:|
| bin_batched_matmul_b32_m128_n128_k128 | 0.615 ± 0.011 | **0.588 ± 0.014** | 1.269 ± 1.677 | 1.496 ± 0.401 | 7.854 ± 4.894 |
| bin_batched_matmul_b32_m64_n64_k64 | 0.121 ± 0.019 | **0.101 ± 0.000** | 0.203 ± 0.001 | 0.396 ± 0.010 | 0.296 ± 0.237 |
| bin_batched_outer_product_compact_j16_k16_o64_t64 | 0.207 ± 0.018 | 0.198 ± 0.003 | **0.060 ± 0.001** | 0.263 ± 0.020 | 0.471 ± 0.957 |
| bin_batched_outer_product_noncompact_j16_k16_o64_t64 | 0.171 ± 0.009 | 0.195 ± 0.004 | **0.060 ± 0.002** | 0.272 ± 0.196 | 3.384 ± 3.773 |
| bin_elementwise_mul_2048x2048 | 0.536 ± 0.019 | **0.485 ± 0.026** | 3.826 ± 0.257 | 7.506 ± 0.280 | 12.974 ± 0.471 |
| bin_elementwise_mul_512x512 | 0.048 ± 0.001 | **0.041 ± 0.001** | 0.047 ± 0.009 | 0.146 ± 0.022 | 0.076 ± 0.018 |
| bin_matmul_1024 | **9.574 ± 0.031** | 9.596 ± 0.069 | 23.839 ± 0.076 | 17.510 ± 0.539 | 25.285 ± 5.818 |
| bin_matmul_256 | 0.156 ± 0.014 | **0.145 ± 0.001** | 0.546 ± 0.010 | 0.401 ± 0.068 | 0.434 ± 0.342 |
| bin_omeinsum_batched_matmul_8x8_batch_4 | 0.009 ± 0.000 | **0.004 ± 0.000** | 0.019 ± 0.002 | 0.075 ± 0.007 | 0.007 ± 0.001 |
| bin_omeinsum_high_d_12x12_contract_4_batch_4 | 0.035 ± 0.000 | **0.029 ± 0.000** | 0.093 ± 0.001 | 0.109 ± 0.013 | 0.046 ± 0.017 |
| bin_omeinsum_matmul_10x10 | 0.019 ± 0.000 | **0.013 ± 0.000** | 0.019 ± 0.000 | 0.046 ± 0.009 | **0.013 ± 0.002** |
| bin_outer_product_4096 | 14.374 ± 0.902 | 14.185 ± 0.561 | **11.435 ± 0.165** | 20.904 ± 0.799 | 192.814 ± 27.698 |
| bin_permuted_r4_abcd_dbef_acef_d32 | 9.041 ± 0.065 | **8.993 ± 0.100** | 20.549 ± 0.445 | 19.085 ± 1.247 | 19.145 ± 4.137 |
| gm_queen5_5_3.wcsp | **592.494 ± 49.144** | 648.978 ± 23.732 | 858.078 ± 27.612 | 1039.748 ± 44.794 | 2301.403 ± 44.177 |
| lm_batch_likelihood_brackets_4_4d | **7.807 ± 0.318** | 10.585 ± 0.217 | 9.235 ± 0.340 | 12.710 ± 0.755 | 23.041 ± 31.228 |
| lm_batch_likelihood_sentence_3_12d | **13.814 ± 0.134** | 26.700 ± 1.016 | 22.927 ± 0.427 | 28.209 ± 1.485 | 57.335 ± 34.707 |
| lm_batch_likelihood_sentence_4_4d | **7.175 ± 0.339** | 11.081 ± 0.312 | 10.113 ± 0.415 | 13.149 ± 0.753 | 21.415 ± 4.669 |
| nary_matmul_chain_64 | **0.025 ± 0.000** | **0.025 ± 0.000** | 0.041 ± 0.001 | 0.100 ± 0.006 | 0.045 ± 0.025 |
| str_matrix_chain_multiplication_100 | **2.440 ± 0.033** | 3.593 ± 0.040 | 6.057 ± 0.058 | 8.515 ± 0.231 | 9.882 ± 11.751 |
| str_mps_varying_inner_product_200 | **8.178 ± 0.095** | 10.635 ± 0.398 | 13.138 ± 1.245 | 15.510 ± 0.365 | 15.237 ± 2.042 |
| str_nw_mera_closed_120 | 329.757 ± 6.272 | **295.382 ± 11.704** | 539.543 ± 16.612 | 528.589 ± 41.211 | 605.346 ± 48.572 |
| str_nw_mera_open_26 | **298.510 ± 8.181** | 376.625 ± 9.953 | 410.968 ± 18.002 | 581.010 ± 18.705 | 866.969 ± 54.049 |
| tensornetwork_permutation_focus_step409_316 | **110.386 ± 3.282** | 135.061 ± 3.272 | 241.534 ± 9.288 | 270.651 ± 7.031 | 354.501 ± 23.715 |
| tensornetwork_permutation_light_415 | 123.028 ± 3.339 | **93.691 ± 2.161** | 235.498 ± 7.245 | 271.895 ± 27.493 | 350.377 ± 42.806 |
