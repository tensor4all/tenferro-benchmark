# CPU Einsum Benchmark Results

- Target profile: `evo2-zen5-16c`
- tenferro-rs commit: `4a9a7fdca885c1717fdf5a7c7c6246920e796dcd`
- Benchmark commit: `43d0c6c4349dc7d5e7b73123902b112c109f4486`

Generated from the explicit runs below; each section retains its own provenance and thread settings.

## Threads: 1

Source report: `data/results/evo2-zen5-16c/cpu/einsum/20261223_175340/report.md`.


- Suite: `cpu/einsum`
- Target profile: `evo2-zen5-16c`
- Suite file: `benchmarks/cpu/einsum.yaml`
- Run metadata: `data/results/evo2-zen5-16c/cpu/einsum/20261223_175340/run.yaml`
- Timestamp: `2026-12-23T08:53:41.011987+00:00`

Latest run: `./scripts/run_all.sh 1`.

This file is generated from one suite run under `data/results/evo2-zen5-16c/cpu/einsum/20261223_175340`.

- tenferro-rs commit: `4a9a7fdca885c1717fdf5a7c7c6246920e796dcd`

### CPU Information

- Model: `AMD RYZEN AI MAX+ 395 w/ Radeon 8060S`
- Vendor: `AuthenticAMD`
- Logical CPUs: `16`
- Sockets: `1`
- Cores per socket: `16`
- Threads per core: `1`
- NUMA nodes: `1`
- Transparent huge pages: `madvise (always [madvise] never)`
- Transparent huge page defrag: `madvise (always defer defer+madvise [madvise] never)`
- Python platform: `Linux-7.0.0-44-generic-x86_64-with-glibc2.39`
- L3 domains (shared CPUs): `0-7; 8-15`
- CPU boost: `disabled`
- Container: `none`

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
  - linked BLAS/LAPACK libs: `/home/shinaoka/work/tenferro-bench-weekly/checkout/.venv/lib/python3.12/site-packages/torch/lib/libgomp.so.1`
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

- `data/results/evo2-zen5-16c/cpu/einsum/20261223_175340/jax_cpu_t1_20261223_175340.log`
- `data/results/evo2-zen5-16c/cpu/einsum/20261223_175340/julia_omeinsum_t1_20261223_175340.log`
- `data/results/evo2-zen5-16c/cpu/einsum/20261223_175340/pytorch_cpu_t1_20261223_175340.log`
- `data/results/evo2-zen5-16c/cpu/einsum/20261223_175340/tenferro_eager_t1_20261223_175340.log`
- `data/results/evo2-zen5-16c/cpu/einsum/20261223_175340/tenferro_trace_t1_20261223_175340.log`

##### Strategy: opt_flops

Median ± IQR (ms). JULIA_NUM_THREADS=1, OMP_NUM_THREADS=1, RAYON_NUM_THREADS=1.

| Instance | tenferro-rs trace mode (ms) | tenferro-rs eager mode (ms) | PyTorch Python (ms) | JAX Python (XLA CPU dot) (ms) | OMEinsum.jl OpenBLAS (ms) |
|---|---:|---:|---:|---:|---:|
| bin_batched_matmul_b32_m128_n128_k128 | 1.574 ± 0.004 | **1.550 ± 0.005** | 3.800 ± 0.016 | 3.541 ± 0.011 | 6.194 ± 1.705 |
| bin_batched_matmul_b32_m64_n64_k64 | 0.213 ± 0.001 | **0.206 ± 0.001** | 0.560 ± 0.002 | 0.675 ± 0.014 | 0.533 ± 0.872 |
| bin_batched_outer_product_compact_j16_k16_o64_t64 | 0.665 ± 0.003 | 0.652 ± 0.004 | **0.120 ± 0.001** | 0.423 ± 0.102 | 1.672 ± 0.729 |
| bin_batched_outer_product_noncompact_j16_k16_o64_t64 | 0.867 ± 0.004 | 0.648 ± 0.003 | **0.124 ± 0.023** | 0.417 ± 0.110 | 2.996 ± 2.317 |
| bin_elementwise_mul_2048x2048 | **1.330 ± 0.007** | 1.334 ± 0.035 | 7.740 ± 0.077 | 11.006 ± 0.151 | 8.752 ± 1.737 |
| bin_elementwise_mul_512x512 | 0.076 ± 0.000 | **0.074 ± 0.000** | 0.097 ± 0.018 | 0.277 ± 0.114 | 0.088 ± 0.345 |
| bin_matmul_1024 | 23.791 ± 0.027 | **23.675 ± 0.054** | 88.358 ± 3.216 | 52.261 ± 0.020 | 58.444 ± 3.748 |
| bin_matmul_256 | 0.386 ± 0.004 | **0.382 ± 0.003** | 1.238 ± 0.003 | 0.974 ± 0.014 | 0.779 ± 0.012 |
| bin_omeinsum_batched_matmul_8x8_batch_4 | 0.007 ± 0.000 | **0.004 ± 0.000** | 0.020 ± 0.001 | 0.109 ± 0.007 | 0.011 ± 0.001 |
| bin_omeinsum_high_d_12x12_contract_4_batch_4 | 0.019 ± 0.000 | **0.018 ± 0.000** | 0.093 ± 0.001 | 0.148 ± 0.029 | 0.034 ± 0.002 |
| bin_omeinsum_matmul_10x10 | 0.008 ± 0.000 | **0.005 ± 0.000** | 0.019 ± 0.000 | 0.066 ± 0.004 | 0.018 ± 0.001 |
| bin_outer_product_4096 | 32.411 ± 0.297 | 32.723 ± 2.119 | **26.333 ± 0.959** | 29.297 ± 0.348 | 235.078 ± 40.910 |
| bin_permuted_r4_abcd_dbef_acef_d32 | 25.379 ± 0.023 | **25.090 ± 0.014** | 62.164 ± 0.146 | 54.686 ± 0.844 | 48.425 ± 3.931 |
| gm_queen5_5_3.wcsp | 5022.130 ± 18.307 | 4170.456 ± 16.676 | 4796.955 ± 64.583 | **3643.302 ± 13.178** | 5997.714 ± 38.375 |
| lm_batch_likelihood_brackets_4_4d | 16.634 ± 0.043 | 23.451 ± 0.233 | 23.851 ± 0.077 | **11.880 ± 0.051** | 23.628 ± 19.996 |
| lm_batch_likelihood_sentence_3_12d | **35.353 ± 0.276** | 60.506 ± 0.526 | 58.787 ± 0.248 | 66.138 ± 0.238 | 50.910 ± 5.541 |
| lm_batch_likelihood_sentence_4_4d | 19.083 ± 0.044 | 24.755 ± 0.179 | 27.076 ± 0.187 | **13.451 ± 0.016** | 21.592 ± 4.751 |
| nary_matmul_chain_64 | 0.023 ± 0.000 | **0.017 ± 0.000** | 0.053 ± 0.001 | 0.093 ± 0.005 | 0.042 ± 0.016 |
| str_matrix_chain_multiplication_100 | **5.926 ± 0.016** | 6.138 ± 0.058 | 13.383 ± 0.022 | 11.886 ± 0.068 | 12.290 ± 0.582 |
| str_mps_varying_inner_product_200 | **9.728 ± 0.035** | 10.157 ± 0.079 | 19.319 ± 0.043 | 18.863 ± 0.169 | 19.497 ± 3.690 |
| str_nw_mera_closed_120 | **757.810 ± 2.142** | 780.936 ± 2.681 | 1604.726 ± 4.709 | 1717.754 ± 2.306 | 1187.917 ± 24.718 |
| str_nw_mera_open_26 | **587.550 ± 4.426** | 782.941 ± 2.429 | 999.495 ± 1.502 | 1356.783 ± 4.739 | 1154.303 ± 30.306 |
| tensornetwork_permutation_focus_step409_316 | **187.755 ± 0.789** | 313.235 ± 2.505 | 722.223 ± 1.171 | 2449.186 ± 552.038 | 397.175 ± 87.166 |
| tensornetwork_permutation_light_415 | **182.936 ± 0.648** | 222.658 ± 1.174 | 691.679 ± 1.429 | 2417.996 ± 397.799 | 404.595 ± 10.896 |

##### Strategy: opt_size

Median ± IQR (ms). JULIA_NUM_THREADS=1, OMP_NUM_THREADS=1, RAYON_NUM_THREADS=1.

| Instance | tenferro-rs trace mode (ms) | tenferro-rs eager mode (ms) | PyTorch Python (ms) | JAX Python (XLA CPU dot) (ms) | OMEinsum.jl OpenBLAS (ms) |
|---|---:|---:|---:|---:|---:|
| bin_batched_matmul_b32_m128_n128_k128 | 1.574 ± 0.004 | **1.550 ± 0.005** | 3.800 ± 0.016 | 3.541 ± 0.011 | 6.194 ± 1.705 |
| bin_batched_matmul_b32_m64_n64_k64 | 0.213 ± 0.001 | **0.206 ± 0.001** | 0.560 ± 0.002 | 0.675 ± 0.014 | 0.533 ± 0.872 |
| bin_batched_outer_product_compact_j16_k16_o64_t64 | 0.665 ± 0.003 | 0.652 ± 0.004 | **0.120 ± 0.001** | 0.423 ± 0.102 | 1.672 ± 0.729 |
| bin_batched_outer_product_noncompact_j16_k16_o64_t64 | 0.867 ± 0.004 | 0.648 ± 0.003 | **0.124 ± 0.023** | 0.417 ± 0.110 | 2.996 ± 2.317 |
| bin_elementwise_mul_2048x2048 | **1.330 ± 0.007** | 1.334 ± 0.035 | 7.740 ± 0.077 | 11.006 ± 0.151 | 8.752 ± 1.737 |
| bin_elementwise_mul_512x512 | 0.076 ± 0.000 | **0.074 ± 0.000** | 0.097 ± 0.018 | 0.277 ± 0.114 | 0.088 ± 0.345 |
| bin_matmul_1024 | 23.791 ± 0.027 | **23.675 ± 0.054** | 88.358 ± 3.216 | 52.261 ± 0.020 | 58.444 ± 3.748 |
| bin_matmul_256 | 0.386 ± 0.004 | **0.382 ± 0.003** | 1.238 ± 0.003 | 0.974 ± 0.014 | 0.779 ± 0.012 |
| bin_omeinsum_batched_matmul_8x8_batch_4 | 0.007 ± 0.000 | **0.004 ± 0.000** | 0.020 ± 0.001 | 0.109 ± 0.007 | 0.011 ± 0.001 |
| bin_omeinsum_high_d_12x12_contract_4_batch_4 | 0.019 ± 0.000 | **0.018 ± 0.000** | 0.093 ± 0.001 | 0.148 ± 0.029 | 0.034 ± 0.002 |
| bin_omeinsum_matmul_10x10 | 0.008 ± 0.000 | **0.005 ± 0.000** | 0.019 ± 0.000 | 0.066 ± 0.004 | 0.018 ± 0.001 |
| bin_outer_product_4096 | 32.411 ± 0.297 | 32.723 ± 2.119 | **26.333 ± 0.959** | 29.297 ± 0.348 | 235.078 ± 40.910 |
| bin_permuted_r4_abcd_dbef_acef_d32 | 25.379 ± 0.023 | **25.090 ± 0.014** | 62.164 ± 0.146 | 54.686 ± 0.844 | 48.425 ± 3.931 |
| gm_queen5_5_3.wcsp | **1423.574 ± 7.093** | 1577.625 ± 2.713 | 2031.756 ± 4.667 | 1474.488 ± 6.551 | 2279.205 ± 2.969 |
| lm_batch_likelihood_brackets_4_4d | 18.112 ± 0.045 | 22.189 ± 0.207 | 26.041 ± 0.041 | **12.873 ± 0.189** | 21.679 ± 1.152 |
| lm_batch_likelihood_sentence_3_12d | **38.319 ± 0.308** | 72.975 ± 1.366 | 60.221 ± 0.125 | 62.023 ± 0.561 | 68.421 ± 51.028 |
| lm_batch_likelihood_sentence_4_4d | 17.083 ± 0.049 | 24.564 ± 0.196 | 27.977 ± 0.129 | **12.866 ± 0.079** | 20.945 ± 10.651 |
| nary_matmul_chain_64 | 0.023 ± 0.000 | **0.017 ± 0.000** | 0.053 ± 0.001 | 0.093 ± 0.005 | 0.042 ± 0.016 |
| str_matrix_chain_multiplication_100 | 6.190 ± 0.097 | **6.075 ± 0.044** | 13.352 ± 0.017 | 11.687 ± 0.057 | 12.217 ± 0.477 |
| str_mps_varying_inner_product_200 | **11.567 ± 0.041** | 11.773 ± 0.080 | 17.570 ± 0.041 | 17.538 ± 0.077 | 17.449 ± 1.318 |
| str_nw_mera_closed_120 | 718.234 ± 2.629 | **680.395 ± 2.264** | 1353.140 ± 2.330 | 1459.408 ± 1.485 | 1036.532 ± 19.031 |
| str_nw_mera_open_26 | **594.415 ± 2.219** | 781.486 ± 2.336 | 1024.137 ± 2.012 | 1387.856 ± 2.333 | 1111.445 ± 31.345 |
| tensornetwork_permutation_focus_step409_316 | **187.755 ± 0.789** | 313.235 ± 2.505 | 722.223 ± 1.171 | 2449.186 ± 552.038 | 397.175 ± 87.166 |
| tensornetwork_permutation_light_415 | **182.936 ± 0.648** | 222.658 ± 1.174 | 691.679 ± 1.429 | 2417.996 ± 397.799 | 404.595 ± 10.896 |

## Threads: 4

Source report: `data/results/evo2-zen5-16c/cpu/einsum/20261223_183818/report.md`.


- Suite: `cpu/einsum`
- Target profile: `evo2-zen5-16c`
- Suite file: `benchmarks/cpu/einsum.yaml`
- Run metadata: `data/results/evo2-zen5-16c/cpu/einsum/20261223_183818/run.yaml`
- Timestamp: `2026-12-23T09:38:18.473942+00:00`

Latest run: `./scripts/run_all.sh 4`.

This file is generated from one suite run under `data/results/evo2-zen5-16c/cpu/einsum/20261223_183818`.

- tenferro-rs commit: `4a9a7fdca885c1717fdf5a7c7c6246920e796dcd`

### CPU Information

- Model: `AMD RYZEN AI MAX+ 395 w/ Radeon 8060S`
- Vendor: `AuthenticAMD`
- Logical CPUs: `16`
- Sockets: `1`
- Cores per socket: `16`
- Threads per core: `1`
- NUMA nodes: `1`
- Transparent huge pages: `madvise (always [madvise] never)`
- Transparent huge page defrag: `madvise (always defer defer+madvise [madvise] never)`
- Python platform: `Linux-7.0.0-44-generic-x86_64-with-glibc2.39`
- L3 domains (shared CPUs): `0-7; 8-15`
- CPU boost: `disabled`
- Container: `none`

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
  - linked BLAS/LAPACK libs: `/home/shinaoka/work/tenferro-bench-weekly/checkout/.venv/lib/python3.12/site-packages/torch/lib/libgomp.so.1`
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

- `data/results/evo2-zen5-16c/cpu/einsum/20261223_183818/jax_cpu_t4_20261223_183818.log`
- `data/results/evo2-zen5-16c/cpu/einsum/20261223_183818/julia_omeinsum_t4_20261223_183818.log`
- `data/results/evo2-zen5-16c/cpu/einsum/20261223_183818/pytorch_cpu_t4_20261223_183818.log`
- `data/results/evo2-zen5-16c/cpu/einsum/20261223_183818/tenferro_eager_t4_20261223_183818.log`
- `data/results/evo2-zen5-16c/cpu/einsum/20261223_183818/tenferro_trace_t4_20261223_183818.log`

##### Strategy: opt_flops

Median ± IQR (ms). JULIA_NUM_THREADS=4, OMP_NUM_THREADS=4, RAYON_NUM_THREADS=4.

| Instance | tenferro-rs trace mode (ms) | tenferro-rs eager mode (ms) | PyTorch Python (ms) | JAX Python (XLA CPU dot) (ms) | OMEinsum.jl OpenBLAS (ms) |
|---|---:|---:|---:|---:|---:|
| bin_batched_matmul_b32_m128_n128_k128 | 0.464 ± 0.005 | **0.459 ± 0.005** | 0.996 ± 0.038 | 1.180 ± 0.056 | 3.990 ± 1.630 |
| bin_batched_matmul_b32_m64_n64_k64 | 0.084 ± 0.001 | **0.081 ± 0.001** | 0.157 ± 0.003 | 0.684 ± 0.010 | 0.403 ± 0.625 |
| bin_batched_outer_product_compact_j16_k16_o64_t64 | 0.169 ± 0.001 | 0.167 ± 0.000 | **0.045 ± 0.001** | 0.314 ± 0.128 | 1.131 ± 1.442 |
| bin_batched_outer_product_noncompact_j16_k16_o64_t64 | 0.140 ± 0.001 | 0.165 ± 0.001 | **0.047 ± 0.001** | 0.226 ± 0.125 | 3.968 ± 2.792 |
| bin_elementwise_mul_2048x2048 | 0.381 ± 0.007 | **0.372 ± 0.009** | 2.626 ± 0.375 | 3.759 ± 0.465 | 8.857 ± 0.513 |
| bin_elementwise_mul_512x512 | 0.032 ± 0.001 | **0.028 ± 0.001** | 0.036 ± 0.003 | 0.223 ± 0.102 | 0.088 ± 0.337 |
| bin_matmul_1024 | **6.116 ± 0.014** | 6.117 ± 0.019 | 41.701 ± 1.483 | 13.549 ± 0.075 | 36.496 ± 4.983 |
| bin_matmul_256 | 0.108 ± 0.001 | **0.103 ± 0.000** | 0.651 ± 0.002 | 0.357 ± 0.069 | 0.453 ± 0.016 |
| bin_omeinsum_batched_matmul_8x8_batch_4 | 0.007 ± 0.000 | **0.004 ± 0.000** | 0.020 ± 0.001 | 0.108 ± 0.006 | 0.010 ± 0.001 |
| bin_omeinsum_high_d_12x12_contract_4_batch_4 | 0.019 ± 0.000 | **0.018 ± 0.000** | 0.095 ± 0.002 | 0.152 ± 0.038 | 0.046 ± 0.015 |
| bin_omeinsum_matmul_10x10 | 0.012 ± 0.000 | **0.008 ± 0.000** | 0.019 ± 0.001 | 0.066 ± 0.009 | 0.018 ± 0.001 |
| bin_outer_product_4096 | 8.850 ± 0.690 | 9.538 ± 0.434 | **8.079 ± 0.114** | 8.634 ± 0.303 | 222.092 ± 26.776 |
| bin_permuted_r4_abcd_dbef_acef_d32 | 6.829 ± 0.032 | **6.659 ± 0.014** | 22.888 ± 1.175 | 15.027 ± 0.211 | 29.783 ± 3.186 |
| gm_queen5_5_3.wcsp | 1779.906 ± 8.332 | 1932.022 ± 4.323 | 1790.514 ± 15.970 | **1437.416 ± 20.676** | 5508.410 ± 21.468 |
| lm_batch_likelihood_brackets_4_4d | **6.506 ± 0.058** | 9.106 ± 0.165 | 6.801 ± 0.031 | 11.970 ± 0.514 | 16.383 ± 10.025 |
| lm_batch_likelihood_sentence_3_12d | **9.617 ± 0.043** | 22.507 ± 6.848 | 16.379 ± 0.052 | 23.806 ± 3.849 | 33.222 ± 8.008 |
| lm_batch_likelihood_sentence_4_4d | **7.174 ± 0.046** | 9.192 ± 0.086 | 7.419 ± 0.053 | 12.043 ± 0.408 | 16.605 ± 1.127 |
| nary_matmul_chain_64 | 0.018 ± 0.000 | **0.015 ± 0.000** | 0.040 ± 0.001 | 0.088 ± 0.007 | 0.065 ± 0.015 |
| str_matrix_chain_multiplication_100 | **1.966 ± 0.033** | 2.321 ± 0.020 | 4.917 ± 0.017 | 4.975 ± 0.149 | 7.870 ± 0.638 |
| str_mps_varying_inner_product_200 | **6.048 ± 0.113** | 6.727 ± 0.053 | 12.316 ± 0.054 | 15.219 ± 0.055 | 19.474 ± 3.974 |
| str_nw_mera_closed_120 | **255.856 ± 0.932** | 263.493 ± 1.241 | 518.459 ± 1.190 | 445.905 ± 13.597 | 551.005 ± 9.707 |
| str_nw_mera_open_26 | **231.730 ± 5.144** | 266.817 ± 3.881 | 313.288 ± 1.004 | 350.518 ± 4.184 | 702.944 ± 7.597 |
| tensornetwork_permutation_focus_step409_316 | **91.560 ± 1.855** | 115.226 ± 5.232 | 224.626 ± 1.575 | 586.663 ± 63.775 | 300.151 ± 31.320 |
| tensornetwork_permutation_light_415 | 90.652 ± 2.495 | **73.822 ± 0.465** | 216.032 ± 0.544 | 550.933 ± 85.661 | 300.947 ± 39.094 |

##### Strategy: opt_size

Median ± IQR (ms). JULIA_NUM_THREADS=4, OMP_NUM_THREADS=4, RAYON_NUM_THREADS=4.

| Instance | tenferro-rs trace mode (ms) | tenferro-rs eager mode (ms) | PyTorch Python (ms) | JAX Python (XLA CPU dot) (ms) | OMEinsum.jl OpenBLAS (ms) |
|---|---:|---:|---:|---:|---:|
| bin_batched_matmul_b32_m128_n128_k128 | 0.464 ± 0.005 | **0.459 ± 0.005** | 0.996 ± 0.038 | 1.180 ± 0.056 | 3.990 ± 1.630 |
| bin_batched_matmul_b32_m64_n64_k64 | 0.084 ± 0.001 | **0.081 ± 0.001** | 0.157 ± 0.003 | 0.684 ± 0.010 | 0.403 ± 0.625 |
| bin_batched_outer_product_compact_j16_k16_o64_t64 | 0.169 ± 0.001 | 0.167 ± 0.000 | **0.045 ± 0.001** | 0.314 ± 0.128 | 1.131 ± 1.442 |
| bin_batched_outer_product_noncompact_j16_k16_o64_t64 | 0.140 ± 0.001 | 0.165 ± 0.001 | **0.047 ± 0.001** | 0.226 ± 0.125 | 3.968 ± 2.792 |
| bin_elementwise_mul_2048x2048 | 0.381 ± 0.007 | **0.372 ± 0.009** | 2.626 ± 0.375 | 3.759 ± 0.465 | 8.857 ± 0.513 |
| bin_elementwise_mul_512x512 | 0.032 ± 0.001 | **0.028 ± 0.001** | 0.036 ± 0.003 | 0.223 ± 0.102 | 0.088 ± 0.337 |
| bin_matmul_1024 | **6.116 ± 0.014** | 6.117 ± 0.019 | 41.701 ± 1.483 | 13.549 ± 0.075 | 36.496 ± 4.983 |
| bin_matmul_256 | 0.108 ± 0.001 | **0.103 ± 0.000** | 0.651 ± 0.002 | 0.357 ± 0.069 | 0.453 ± 0.016 |
| bin_omeinsum_batched_matmul_8x8_batch_4 | 0.007 ± 0.000 | **0.004 ± 0.000** | 0.020 ± 0.001 | 0.108 ± 0.006 | 0.010 ± 0.001 |
| bin_omeinsum_high_d_12x12_contract_4_batch_4 | 0.019 ± 0.000 | **0.018 ± 0.000** | 0.095 ± 0.002 | 0.152 ± 0.038 | 0.046 ± 0.015 |
| bin_omeinsum_matmul_10x10 | 0.012 ± 0.000 | **0.008 ± 0.000** | 0.019 ± 0.001 | 0.066 ± 0.009 | 0.018 ± 0.001 |
| bin_outer_product_4096 | 8.850 ± 0.690 | 9.538 ± 0.434 | **8.079 ± 0.114** | 8.634 ± 0.303 | 222.092 ± 26.776 |
| bin_permuted_r4_abcd_dbef_acef_d32 | 6.829 ± 0.032 | **6.659 ± 0.014** | 22.888 ± 1.175 | 15.027 ± 0.211 | 29.783 ± 3.186 |
| gm_queen5_5_3.wcsp | **461.675 ± 1.827** | 502.204 ± 8.407 | 779.513 ± 6.515 | 604.040 ± 17.033 | 2000.901 ± 35.250 |
| lm_batch_likelihood_brackets_4_4d | **6.786 ± 0.026** | 8.381 ± 0.092 | 7.492 ± 0.064 | 11.711 ± 0.469 | 19.641 ± 21.340 |
| lm_batch_likelihood_sentence_3_12d | **11.670 ± 0.075** | 23.562 ± 0.332 | 16.887 ± 0.190 | 27.563 ± 3.280 | 45.510 ± 25.302 |
| lm_batch_likelihood_sentence_4_4d | **6.352 ± 0.044** | 8.899 ± 0.061 | 8.174 ± 0.064 | 11.847 ± 0.416 | 17.920 ± 4.994 |
| nary_matmul_chain_64 | 0.018 ± 0.000 | **0.015 ± 0.000** | 0.040 ± 0.001 | 0.088 ± 0.007 | 0.065 ± 0.015 |
| str_matrix_chain_multiplication_100 | **2.252 ± 0.101** | 2.462 ± 0.112 | 4.913 ± 0.015 | 4.983 ± 0.062 | 8.013 ± 1.064 |
| str_mps_varying_inner_product_200 | **7.357 ± 0.076** | 8.183 ± 0.101 | 12.558 ± 0.064 | 14.222 ± 0.200 | 17.576 ± 1.452 |
| str_nw_mera_closed_120 | 257.090 ± 0.976 | **224.613 ± 0.644** | 410.275 ± 2.107 | 365.424 ± 8.893 | 466.184 ± 14.267 |
| str_nw_mera_open_26 | **232.665 ± 0.501** | 274.579 ± 1.432 | 313.631 ± 1.195 | 358.385 ± 4.469 | 648.312 ± 30.835 |
| tensornetwork_permutation_focus_step409_316 | **91.560 ± 1.855** | 115.226 ± 5.232 | 224.626 ± 1.575 | 586.663 ± 63.775 | 300.151 ± 31.320 |
| tensornetwork_permutation_light_415 | 90.652 ± 2.495 | **73.822 ± 0.465** | 216.032 ± 0.544 | 550.933 ± 85.661 | 300.947 ± 39.094 |

## Threads: 8

Source report: `data/results/evo2-zen5-16c/cpu/einsum/20261223_190908/report.md`.


- Suite: `cpu/einsum`
- Target profile: `evo2-zen5-16c`
- Suite file: `benchmarks/cpu/einsum.yaml`
- Run metadata: `data/results/evo2-zen5-16c/cpu/einsum/20261223_190908/run.yaml`
- Timestamp: `2026-12-23T10:09:08.342856+00:00`

Latest run: `./scripts/run_all.sh 8`.

This file is generated from one suite run under `data/results/evo2-zen5-16c/cpu/einsum/20261223_190908`.

- tenferro-rs commit: `4a9a7fdca885c1717fdf5a7c7c6246920e796dcd`

### CPU Information

- Model: `AMD RYZEN AI MAX+ 395 w/ Radeon 8060S`
- Vendor: `AuthenticAMD`
- Logical CPUs: `16`
- Sockets: `1`
- Cores per socket: `16`
- Threads per core: `1`
- NUMA nodes: `1`
- Transparent huge pages: `madvise (always [madvise] never)`
- Transparent huge page defrag: `madvise (always defer defer+madvise [madvise] never)`
- Python platform: `Linux-7.0.0-44-generic-x86_64-with-glibc2.39`
- L3 domains (shared CPUs): `0-7; 8-15`
- CPU boost: `disabled`
- Container: `none`

### Thread Environment

- OMP_NUM_THREADS: `8`
- OMP_THREAD_LIMIT: `8`
- OMP_DYNAMIC: `FALSE`
- RAYON_NUM_THREADS: `8`
- OPENBLAS_NUM_THREADS: `8`
- GOTO_NUM_THREADS: `8`
- MKL_NUM_THREADS: `8`
- VECLIB_MAXIMUM_THREADS: `8`
- VECLIB_NUM_THREADS: `8`
- NUMEXPR_NUM_THREADS: `8`
- BLIS_NUM_THREADS: `8`
- XLA_FLAGS: `--xla_cpu_multi_thread_eigen=true --xla_cpu_experimental_ynn_fusion_type= intra_op_parallelism_threads=8`

### Tenferro CPU BLAS Backend

- tenferro-rs features: `native`

### Python Backend Providers

- PyTorch: BLAS provider `mkl`, version `2.12.0+cpu`, BLAS_INFO `mkl`, LAPACK_INFO `mkl`
  - linked BLAS/LAPACK libs: `/home/shinaoka/work/tenferro-bench-weekly/checkout/.venv/lib/python3.12/site-packages/torch/lib/libgomp.so.1`
- JAX: dot backend `xla_cpu`, version `0.10.1`, jaxlib `0.10.1`, default backend `cpu`, LAPACK provider `none_detected`

### Julia / OMEinsum.jl Backend

- Julia: version `1.13.4`, OMEinsum.jl `0.9.4`, BLAS provider `LBTConfig([ILP64] libopenblas64_.so)`, probe threads `8`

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

- `data/results/evo2-zen5-16c/cpu/einsum/20261223_190908/jax_cpu_t8_20261223_190908.log`
- `data/results/evo2-zen5-16c/cpu/einsum/20261223_190908/julia_omeinsum_t8_20261223_190908.log`
- `data/results/evo2-zen5-16c/cpu/einsum/20261223_190908/pytorch_cpu_t8_20261223_190908.log`
- `data/results/evo2-zen5-16c/cpu/einsum/20261223_190908/tenferro_eager_t8_20261223_190908.log`
- `data/results/evo2-zen5-16c/cpu/einsum/20261223_190908/tenferro_trace_t8_20261223_190908.log`

##### Strategy: opt_flops

Median ± IQR (ms). JULIA_NUM_THREADS=8, OMP_NUM_THREADS=8, RAYON_NUM_THREADS=8.

| Instance | tenferro-rs trace mode (ms) | tenferro-rs eager mode (ms) | PyTorch Python (ms) | JAX Python (XLA CPU dot) (ms) | OMEinsum.jl OpenBLAS (ms) |
|---|---:|---:|---:|---:|---:|
| bin_batched_matmul_b32_m128_n128_k128 | 0.272 ± 0.005 | **0.266 ± 0.004** | 0.509 ± 0.007 | 0.820 ± 0.048 | 4.697 ± 0.892 |
| bin_batched_matmul_b32_m64_n64_k64 | 0.065 ± 0.001 | **0.058 ± 0.001** | 0.090 ± 0.002 | 0.680 ± 0.013 | 0.407 ± 0.332 |
| bin_batched_outer_product_compact_j16_k16_o64_t64 | 0.110 ± 0.018 | 0.090 ± 0.000 | **0.035 ± 0.001** | 0.297 ± 0.140 | 0.416 ± 0.312 |
| bin_batched_outer_product_noncompact_j16_k16_o64_t64 | 0.076 ± 0.002 | 0.090 ± 0.001 | **0.036 ± 0.001** | 0.302 ± 0.133 | 1.939 ± 1.757 |
| bin_elementwise_mul_2048x2048 | **0.179 ± 0.002** | 0.182 ± 0.001 | 1.640 ± 0.130 | 3.693 ± 0.215 | 8.926 ± 0.411 |
| bin_elementwise_mul_512x512 | 0.019 ± 0.000 | **0.018 ± 0.000** | 0.023 ± 0.000 | 0.198 ± 0.094 | 0.087 ± 0.363 |
| bin_matmul_1024 | 3.135 ± 0.007 | **3.119 ± 0.009** | 20.560 ± 0.234 | 7.814 ± 0.335 | 34.508 ± 4.741 |
| bin_matmul_256 | 0.062 ± 0.000 | **0.056 ± 0.000** | 0.323 ± 0.003 | 0.327 ± 0.055 | 0.759 ± 0.385 |
| bin_omeinsum_batched_matmul_8x8_batch_4 | 0.007 ± 0.000 | **0.004 ± 0.000** | 0.019 ± 0.001 | 0.109 ± 0.007 | 0.011 ± 0.001 |
| bin_omeinsum_high_d_12x12_contract_4_batch_4 | 0.019 ± 0.000 | **0.018 ± 0.000** | 0.093 ± 0.001 | 0.209 ± 0.150 | 0.034 ± 0.002 |
| bin_omeinsum_matmul_10x10 | 0.012 ± 0.000 | **0.008 ± 0.000** | 0.022 ± 0.000 | 0.075 ± 0.011 | 0.021 ± 0.001 |
| bin_outer_product_4096 | **4.458 ± 0.544** | 5.929 ± 0.180 | 5.414 ± 0.357 | 9.440 ± 1.048 | 218.824 ± 27.376 |
| bin_permuted_r4_abcd_dbef_acef_d32 | 3.782 ± 0.027 | **3.675 ± 0.013** | 10.670 ± 0.143 | 9.285 ± 0.742 | 26.872 ± 2.251 |
| gm_queen5_5_3.wcsp | 1237.534 ± 4.629 | 1229.878 ± 6.895 | **1145.671 ± 2.223** | 1411.094 ± 15.100 | 5480.860 ± 43.288 |
| lm_batch_likelihood_brackets_4_4d | **4.517 ± 0.052** | 6.570 ± 0.063 | 4.704 ± 0.032 | 15.675 ± 1.462 | 20.182 ± 10.907 |
| lm_batch_likelihood_sentence_3_12d | **5.647 ± 0.012** | 13.929 ± 0.150 | 10.338 ± 0.031 | 21.599 ± 3.368 | 28.152 ± 2.746 |
| lm_batch_likelihood_sentence_4_4d | **5.147 ± 0.056** | 6.806 ± 0.084 | 5.214 ± 0.040 | 12.186 ± 0.327 | 15.726 ± 1.061 |
| nary_matmul_chain_64 | 0.017 ± 0.000 | **0.015 ± 0.000** | 0.033 ± 0.001 | 0.094 ± 0.021 | 0.040 ± 0.006 |
| str_matrix_chain_multiplication_100 | **1.386 ± 0.041** | 1.971 ± 0.144 | 3.553 ± 0.102 | 6.125 ± 0.694 | 7.150 ± 0.450 |
| str_mps_varying_inner_product_200 | **5.317 ± 0.067** | 6.943 ± 0.046 | 10.306 ± 0.067 | 19.552 ± 0.326 | 19.187 ± 2.488 |
| str_nw_mera_closed_120 | **161.667 ± 0.486** | 194.190 ± 1.095 | 338.933 ± 2.051 | 284.634 ± 16.610 | 468.502 ± 55.707 |
| str_nw_mera_open_26 | **187.033 ± 2.872** | 208.991 ± 2.880 | 200.206 ± 1.371 | 244.600 ± 7.450 | 628.006 ± 22.913 |
| tensornetwork_permutation_focus_step409_316 | **60.794 ± 0.739** | 134.396 ± 3.670 | 130.872 ± 0.890 | 563.185 ± 76.478 | 283.484 ± 43.234 |
| tensornetwork_permutation_light_415 | **61.715 ± 0.863** | 93.676 ± 3.009 | 127.850 ± 0.357 | 535.748 ± 73.391 | 286.156 ± 8.429 |

##### Strategy: opt_size

Median ± IQR (ms). JULIA_NUM_THREADS=8, OMP_NUM_THREADS=8, RAYON_NUM_THREADS=8.

| Instance | tenferro-rs trace mode (ms) | tenferro-rs eager mode (ms) | PyTorch Python (ms) | JAX Python (XLA CPU dot) (ms) | OMEinsum.jl OpenBLAS (ms) |
|---|---:|---:|---:|---:|---:|
| bin_batched_matmul_b32_m128_n128_k128 | 0.272 ± 0.005 | **0.266 ± 0.004** | 0.509 ± 0.007 | 0.820 ± 0.048 | 4.697 ± 0.892 |
| bin_batched_matmul_b32_m64_n64_k64 | 0.065 ± 0.001 | **0.058 ± 0.001** | 0.090 ± 0.002 | 0.680 ± 0.013 | 0.407 ± 0.332 |
| bin_batched_outer_product_compact_j16_k16_o64_t64 | 0.110 ± 0.018 | 0.090 ± 0.000 | **0.035 ± 0.001** | 0.297 ± 0.140 | 0.416 ± 0.312 |
| bin_batched_outer_product_noncompact_j16_k16_o64_t64 | 0.076 ± 0.002 | 0.090 ± 0.001 | **0.036 ± 0.001** | 0.302 ± 0.133 | 1.939 ± 1.757 |
| bin_elementwise_mul_2048x2048 | **0.179 ± 0.002** | 0.182 ± 0.001 | 1.640 ± 0.130 | 3.693 ± 0.215 | 8.926 ± 0.411 |
| bin_elementwise_mul_512x512 | 0.019 ± 0.000 | **0.018 ± 0.000** | 0.023 ± 0.000 | 0.198 ± 0.094 | 0.087 ± 0.363 |
| bin_matmul_1024 | 3.135 ± 0.007 | **3.119 ± 0.009** | 20.560 ± 0.234 | 7.814 ± 0.335 | 34.508 ± 4.741 |
| bin_matmul_256 | 0.062 ± 0.000 | **0.056 ± 0.000** | 0.323 ± 0.003 | 0.327 ± 0.055 | 0.759 ± 0.385 |
| bin_omeinsum_batched_matmul_8x8_batch_4 | 0.007 ± 0.000 | **0.004 ± 0.000** | 0.019 ± 0.001 | 0.109 ± 0.007 | 0.011 ± 0.001 |
| bin_omeinsum_high_d_12x12_contract_4_batch_4 | 0.019 ± 0.000 | **0.018 ± 0.000** | 0.093 ± 0.001 | 0.209 ± 0.150 | 0.034 ± 0.002 |
| bin_omeinsum_matmul_10x10 | 0.012 ± 0.000 | **0.008 ± 0.000** | 0.022 ± 0.000 | 0.075 ± 0.011 | 0.021 ± 0.001 |
| bin_outer_product_4096 | **4.458 ± 0.544** | 5.929 ± 0.180 | 5.414 ± 0.357 | 9.440 ± 1.048 | 218.824 ± 27.376 |
| bin_permuted_r4_abcd_dbef_acef_d32 | 3.782 ± 0.027 | **3.675 ± 0.013** | 10.670 ± 0.143 | 9.285 ± 0.742 | 26.872 ± 2.251 |
| gm_queen5_5_3.wcsp | **315.356 ± 1.846** | 318.935 ± 2.746 | 499.584 ± 1.559 | 520.894 ± 10.632 | 1965.524 ± 26.962 |
| lm_batch_likelihood_brackets_4_4d | **4.666 ± 0.041** | 6.301 ± 0.062 | 5.041 ± 0.048 | 11.752 ± 0.325 | 19.049 ± 22.889 |
| lm_batch_likelihood_sentence_3_12d | **6.703 ± 0.063** | 16.477 ± 0.255 | 10.325 ± 0.017 | 21.881 ± 3.115 | 41.584 ± 23.230 |
| lm_batch_likelihood_sentence_4_4d | **4.436 ± 0.049** | 6.665 ± 0.079 | 5.175 ± 0.031 | 12.087 ± 0.554 | 18.730 ± 4.783 |
| nary_matmul_chain_64 | 0.017 ± 0.000 | **0.015 ± 0.000** | 0.033 ± 0.001 | 0.094 ± 0.021 | 0.040 ± 0.006 |
| str_matrix_chain_multiplication_100 | **1.295 ± 0.007** | 1.974 ± 0.139 | 3.568 ± 0.130 | 5.384 ± 0.119 | 7.529 ± 2.216 |
| str_mps_varying_inner_product_200 | **6.688 ± 0.053** | 7.693 ± 0.085 | 10.227 ± 0.049 | 14.318 ± 0.206 | 18.424 ± 2.254 |
| str_nw_mera_closed_120 | 219.646 ± 1.133 | **183.411 ± 1.774** | 254.361 ± 0.599 | 217.160 ± 6.392 | 380.008 ± 19.104 |
| str_nw_mera_open_26 | **190.702 ± 5.758** | 210.154 ± 3.296 | 197.584 ± 2.300 | 250.209 ± 8.241 | 592.353 ± 18.415 |
| tensornetwork_permutation_focus_step409_316 | **60.794 ± 0.739** | 134.396 ± 3.670 | 130.872 ± 0.890 | 563.185 ± 76.478 | 283.484 ± 43.234 |
| tensornetwork_permutation_light_415 | **61.715 ± 0.863** | 93.676 ± 3.009 | 127.850 ± 0.357 | 535.748 ± 73.391 | 286.156 ± 8.429 |
