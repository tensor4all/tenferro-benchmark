# CPU Einsum Benchmark Results

- Target profile: `mac-cpu`
- tenferro-rs commit: `1ba9f33521691170c763dfce9b6c9bb56ca523c2`
- Benchmark commit: `e2e5dceeba8716fff613ceea5392ebd4fa73bd31`

Generated from the explicit runs below; each section retains its own provenance and thread settings.

## Threads: 1

Source report: `data/results/mac-cpu/cpu/einsum/20261129_172334/report.md`.


- Suite: `cpu/einsum`
- Target profile: `mac-cpu`
- Suite file: `benchmarks/cpu/einsum.yaml`
- Run metadata: `data/results/mac-cpu/cpu/einsum/20261129_172334/run.yaml`
- Timestamp: `2026-11-29T17:23:34.813040+00:00`

Latest run: `./scripts/run_all.sh 1`.

This file is generated from one suite run under `data/results/mac-cpu/cpu/einsum/20261129_172334`.

- tenferro-rs commit: `1ba9f33521691170c763dfce9b6c9bb56ca523c2`

### CPU Information

- Model: `Apple M1 (Virtual)`
- Vendor: `Apple`
- Logical CPUs: `3`
- Physical CPUs: `3`
- Sockets: `1`
- Cores per socket: `3`
- Threads per core: `1`
- NUMA nodes: `1`
- Performance levels: `Standard: 3 physical / 3 logical (L1i 192 KiB, L1d 128 KiB, L2 12 MiB, 3 CPUs/L2)`
- Python platform: `macOS-26.7.2-arm64-arm-64bit-Mach-O`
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

- PyTorch: BLAS provider `accelerate`, version `2.12.0`, BLAS_INFO `accelerate`, LAPACK_INFO `accelerate`
  - linked BLAS/LAPACK libs: `/System/Library/Frameworks/Accelerate.framework/Versions/A/Accelerate`; `@rpath/libomp.dylib`
- JAX: dot backend `xla_cpu`, version `0.10.1`, jaxlib `0.10.1`, default backend `cpu`, LAPACK provider `internal_lapack`
  - linked LAPACK libs: `bazel-out/darwin_arm64-opt/bin/jaxlib/cpu/_lapack.so`

### Julia / OMEinsum.jl Backend

- Julia: version `1.13.4`, OMEinsum.jl `0.9.4`, BLAS provider `LBTConfig([ILP64] libopenblas64_.0.3.30.dylib)`, probe threads `1`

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

- `data/results/mac-cpu/cpu/einsum/20261129_172334/jax_cpu_t1_20261129_172334.log`
- `data/results/mac-cpu/cpu/einsum/20261129_172334/julia_omeinsum_t1_20261129_172334.log`
- `data/results/mac-cpu/cpu/einsum/20261129_172334/pytorch_cpu_t1_20261129_172334.log`
- `data/results/mac-cpu/cpu/einsum/20261129_172334/tenferro_eager_t1_20261129_172334.log`
- `data/results/mac-cpu/cpu/einsum/20261129_172334/tenferro_trace_t1_20261129_172334.log`

##### Strategy: opt_flops

Median ± IQR (ms). JULIA_NUM_THREADS=1, OMP_NUM_THREADS=1, RAYON_NUM_THREADS=1.

| Instance | tenferro-rs trace mode (ms) | tenferro-rs eager mode (ms) | PyTorch Python (ms) | JAX Python (XLA CPU dot) (ms) | OMEinsum.jl OpenBLAS (ms) |
|---|---:|---:|---:|---:|---:|
| bin_batched_matmul_b32_m128_n128_k128 | 4.579 ± 1.238 | 4.620 ± 4.357 | **0.848 ± 0.147** | 4.482 ± 0.941 | 5.214 ± 1.730 |
| bin_batched_matmul_b32_m64_n64_k64 | 0.596 ± 0.047 | 0.474 ± 0.024 | **0.135 ± 0.010** | 1.268 ± 2.062 | 0.929 ± 4.132 |
| bin_batched_outer_product_compact_j16_k16_o64_t64 | **0.288 ± 0.151** | 0.890 ± 0.449 | 0.311 ± 0.096 | 0.468 ± 0.171 | 0.698 ± 0.672 |
| bin_batched_outer_product_noncompact_j16_k16_o64_t64 | 1.338 ± 0.510 | 0.355 ± 0.648 | **0.231 ± 0.036** | 0.393 ± 0.058 | 1.481 ± 3.573 |
| bin_elementwise_mul_2048x2048 | 3.975 ± 1.989 | 4.111 ± 2.357 | **2.528 ± 0.280** | 3.377 ± 0.299 | 4.697 ± 2.889 |
| bin_elementwise_mul_512x512 | 0.157 ± 0.271 | 0.276 ± 0.021 | 0.096 ± 0.022 | 0.335 ± 0.097 | **0.081 ± 0.208** |
| bin_matmul_1024 | 75.834 ± 20.747 | 78.914 ± 26.730 | **16.251 ± 4.039** | 57.878 ± 4.206 | 79.839 ± 26.682 |
| bin_matmul_256 | 0.904 ± 0.208 | 0.847 ± 0.048 | **0.133 ± 0.005** | 0.984 ± 0.042 | 0.948 ± 0.124 |
| bin_omeinsum_batched_matmul_8x8_batch_4 | 0.007 ± 0.000 | **0.005 ± 0.010** | 0.018 ± 0.001 | 0.087 ± 0.006 | 0.010 ± 0.002 |
| bin_omeinsum_high_d_12x12_contract_4_batch_4 | **0.021 ± 0.000** | 0.076 ± 0.064 | 0.137 ± 0.068 | 0.188 ± 0.104 | 0.095 ± 0.024 |
| bin_omeinsum_matmul_10x10 | **0.013 ± 0.000** | 0.023 ± 0.008 | 0.017 ± 0.003 | 0.127 ± 0.017 | 0.041 ± 0.010 |
| bin_outer_product_4096 | 6.576 ± 2.790 | 7.135 ± 5.089 | 3.509 ± 0.217 | **3.293 ± 1.108** | 270.914 ± 19.758 |
| bin_permuted_r4_abcd_dbef_acef_d32 | 139.073 ± 29.108 | 141.531 ± 47.577 | **12.340 ± 6.756** | 72.409 ± 5.630 | 60.559 ± 13.063 |
| gm_queen5_5_3.wcsp | 6162.174 ± 1678.216 | 6679.884 ± 1635.322 | **4990.320 ± 570.335** | 6668.819 ± 2584.861 | 8551.568 ± 872.163 |
| lm_batch_likelihood_brackets_4_4d | 28.717 ± 10.325 | 31.675 ± 7.113 | **13.482 ± 1.378** | 18.544 ± 3.208 | 32.528 ± 35.021 |
| lm_batch_likelihood_sentence_3_12d | 117.807 ± 28.890 | 106.813 ± 17.543 | **25.086 ± 1.755** | 76.810 ± 13.006 | 92.268 ± 29.166 |
| lm_batch_likelihood_sentence_4_4d | 33.485 ± 8.901 | 32.833 ± 10.816 | **16.568 ± 3.893** | 18.027 ± 2.740 | 27.929 ± 32.106 |
| nary_matmul_chain_64 | 0.043 ± 0.013 | 0.035 ± 0.000 | **0.023 ± 0.001** | 0.192 ± 0.045 | 0.124 ± 0.101 |
| str_matrix_chain_multiplication_100 | 13.363 ± 2.797 | 16.612 ± 8.648 | **5.412 ± 2.086** | 16.564 ± 1.379 | 15.061 ± 10.455 |
| str_mps_varying_inner_product_200 | 25.973 ± 13.757 | 19.560 ± 2.631 | **7.799 ± 0.687** | 19.555 ± 3.000 | 18.524 ± 6.377 |
| str_nw_mera_closed_120 | 2910.225 ± 367.345 | 2611.189 ± 421.745 | **347.876 ± 135.337** | 1738.459 ± 407.464 | 1681.850 ± 364.494 |
| str_nw_mera_open_26 | 1907.146 ± 111.992 | 1720.223 ± 396.130 | **234.389 ± 14.553** | 1658.931 ± 534.983 | 1127.184 ± 90.462 |
| tensornetwork_permutation_focus_step409_316 | 362.718 ± 67.381 | 315.161 ± 16.049 | 286.718 ± 20.319 | 416.141 ± 67.791 | **227.929 ± 20.673** |
| tensornetwork_permutation_light_415 | 338.513 ± 56.613 | 267.739 ± 89.756 | **236.528 ± 9.929** | 450.189 ± 90.324 | 246.644 ± 31.564 |

##### Strategy: opt_size

Median ± IQR (ms). JULIA_NUM_THREADS=1, OMP_NUM_THREADS=1, RAYON_NUM_THREADS=1.

| Instance | tenferro-rs trace mode (ms) | tenferro-rs eager mode (ms) | PyTorch Python (ms) | JAX Python (XLA CPU dot) (ms) | OMEinsum.jl OpenBLAS (ms) |
|---|---:|---:|---:|---:|---:|
| bin_batched_matmul_b32_m128_n128_k128 | 4.579 ± 1.238 | 4.620 ± 4.357 | **0.848 ± 0.147** | 4.482 ± 0.941 | 5.214 ± 1.730 |
| bin_batched_matmul_b32_m64_n64_k64 | 0.596 ± 0.047 | 0.474 ± 0.024 | **0.135 ± 0.010** | 1.268 ± 2.062 | 0.929 ± 4.132 |
| bin_batched_outer_product_compact_j16_k16_o64_t64 | **0.288 ± 0.151** | 0.890 ± 0.449 | 0.311 ± 0.096 | 0.468 ± 0.171 | 0.698 ± 0.672 |
| bin_batched_outer_product_noncompact_j16_k16_o64_t64 | 1.338 ± 0.510 | 0.355 ± 0.648 | **0.231 ± 0.036** | 0.393 ± 0.058 | 1.481 ± 3.573 |
| bin_elementwise_mul_2048x2048 | 3.975 ± 1.989 | 4.111 ± 2.357 | **2.528 ± 0.280** | 3.377 ± 0.299 | 4.697 ± 2.889 |
| bin_elementwise_mul_512x512 | 0.157 ± 0.271 | 0.276 ± 0.021 | 0.096 ± 0.022 | 0.335 ± 0.097 | **0.081 ± 0.208** |
| bin_matmul_1024 | 75.834 ± 20.747 | 78.914 ± 26.730 | **16.251 ± 4.039** | 57.878 ± 4.206 | 79.839 ± 26.682 |
| bin_matmul_256 | 0.904 ± 0.208 | 0.847 ± 0.048 | **0.133 ± 0.005** | 0.984 ± 0.042 | 0.948 ± 0.124 |
| bin_omeinsum_batched_matmul_8x8_batch_4 | 0.007 ± 0.000 | **0.005 ± 0.010** | 0.018 ± 0.001 | 0.087 ± 0.006 | 0.010 ± 0.002 |
| bin_omeinsum_high_d_12x12_contract_4_batch_4 | **0.021 ± 0.000** | 0.076 ± 0.064 | 0.137 ± 0.068 | 0.188 ± 0.104 | 0.095 ± 0.024 |
| bin_omeinsum_matmul_10x10 | **0.013 ± 0.000** | 0.023 ± 0.008 | 0.017 ± 0.003 | 0.127 ± 0.017 | 0.041 ± 0.010 |
| bin_outer_product_4096 | 6.576 ± 2.790 | 7.135 ± 5.089 | 3.509 ± 0.217 | **3.293 ± 1.108** | 270.914 ± 19.758 |
| bin_permuted_r4_abcd_dbef_acef_d32 | 139.073 ± 29.108 | 141.531 ± 47.577 | **12.340 ± 6.756** | 72.409 ± 5.630 | 60.559 ± 13.063 |
| gm_queen5_5_3.wcsp | 3057.864 ± 524.228 | 2007.182 ± 382.537 | **1256.557 ± 191.685** | 1346.845 ± 207.217 | 2106.088 ± 288.282 |
| lm_batch_likelihood_brackets_4_4d | 36.763 ± 4.467 | 24.453 ± 4.882 | 17.439 ± 2.028 | **12.697 ± 0.471** | 24.239 ± 14.151 |
| lm_batch_likelihood_sentence_3_12d | 126.628 ± 15.262 | 92.338 ± 7.936 | **28.886 ± 7.109** | 51.181 ± 1.879 | 88.196 ± 33.067 |
| lm_batch_likelihood_sentence_4_4d | 34.022 ± 9.006 | 26.220 ± 2.957 | **16.280 ± 2.930** | 17.477 ± 1.421 | 23.093 ± 25.615 |
| nary_matmul_chain_64 | 0.043 ± 0.013 | 0.035 ± 0.000 | **0.023 ± 0.001** | 0.192 ± 0.045 | 0.124 ± 0.101 |
| str_matrix_chain_multiplication_100 | 20.493 ± 8.202 | 14.673 ± 1.229 | **5.402 ± 0.334** | 19.511 ± 4.415 | 15.891 ± 2.217 |
| str_mps_varying_inner_product_200 | 30.537 ± 10.214 | 21.190 ± 3.643 | **9.330 ± 0.857** | 34.760 ± 13.303 | 17.163 ± 1.344 |
| str_nw_mera_closed_120 | 2474.533 ± 320.482 | 2459.358 ± 303.782 | **339.240 ± 50.345** | 1682.582 ± 239.918 | 1307.937 ± 169.142 |
| str_nw_mera_open_26 | 1962.004 ± 661.532 | 1761.364 ± 217.590 | **238.181 ± 48.477** | 1346.274 ± 75.281 | 1045.431 ± 30.636 |
| tensornetwork_permutation_focus_step409_316 | 362.718 ± 67.381 | 315.161 ± 16.049 | 286.718 ± 20.319 | 416.141 ± 67.791 | **227.929 ± 20.673** |
| tensornetwork_permutation_light_415 | 338.513 ± 56.613 | 267.739 ± 89.756 | **236.528 ± 9.929** | 450.189 ± 90.324 | 246.644 ± 31.564 |

## Threads: 4

Source report: `data/results/mac-cpu/cpu/einsum/20261129_180039/report.md`.


- Suite: `cpu/einsum`
- Target profile: `mac-cpu`
- Suite file: `benchmarks/cpu/einsum.yaml`
- Run metadata: `data/results/mac-cpu/cpu/einsum/20261129_180039/run.yaml`
- Timestamp: `2026-11-29T18:00:39.099847+00:00`

Latest run: `./scripts/run_all.sh 4`.

This file is generated from one suite run under `data/results/mac-cpu/cpu/einsum/20261129_180039`.

- tenferro-rs commit: `1ba9f33521691170c763dfce9b6c9bb56ca523c2`

### CPU Information

- Model: `Apple M1 (Virtual)`
- Vendor: `Apple`
- Logical CPUs: `3`
- Physical CPUs: `3`
- Sockets: `1`
- Cores per socket: `3`
- Threads per core: `1`
- NUMA nodes: `1`
- Performance levels: `Standard: 3 physical / 3 logical (L1i 192 KiB, L1d 128 KiB, L2 12 MiB, 3 CPUs/L2)`
- Python platform: `macOS-26.7.2-arm64-arm-64bit-Mach-O`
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

- PyTorch: BLAS provider `accelerate`, version `2.12.0`, BLAS_INFO `accelerate`, LAPACK_INFO `accelerate`
  - linked BLAS/LAPACK libs: `/System/Library/Frameworks/Accelerate.framework/Versions/A/Accelerate`; `@rpath/libomp.dylib`
- JAX: dot backend `xla_cpu`, version `0.10.1`, jaxlib `0.10.1`, default backend `cpu`, LAPACK provider `internal_lapack`
  - linked LAPACK libs: `bazel-out/darwin_arm64-opt/bin/jaxlib/cpu/_lapack.so`

### Julia / OMEinsum.jl Backend

- Julia: version `1.13.4`, OMEinsum.jl `0.9.4`, BLAS provider `LBTConfig([ILP64] libopenblas64_.0.3.30.dylib)`, probe threads `4`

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

- `data/results/mac-cpu/cpu/einsum/20261129_180039/jax_cpu_t4_20261129_180039.log`
- `data/results/mac-cpu/cpu/einsum/20261129_180039/julia_omeinsum_t4_20261129_180039.log`
- `data/results/mac-cpu/cpu/einsum/20261129_180039/pytorch_cpu_t4_20261129_180039.log`
- `data/results/mac-cpu/cpu/einsum/20261129_180039/tenferro_eager_t4_20261129_180039.log`
- `data/results/mac-cpu/cpu/einsum/20261129_180039/tenferro_trace_t4_20261129_180039.log`

##### Strategy: opt_flops

Median ± IQR (ms). JULIA_NUM_THREADS=4, OMP_NUM_THREADS=4, RAYON_NUM_THREADS=4.

| Instance | tenferro-rs trace mode (ms) | tenferro-rs eager mode (ms) | PyTorch Python (ms) | JAX Python (XLA CPU dot) (ms) | OMEinsum.jl OpenBLAS (ms) |
|---|---:|---:|---:|---:|---:|
| bin_batched_matmul_b32_m128_n128_k128 | 3.443 ± 0.294 | 2.469 ± 0.327 | **0.756 ± 0.063** | 2.919 ± 1.456 | 86.040 ± 21.465 |
| bin_batched_matmul_b32_m64_n64_k64 | 0.506 ± 0.023 | 0.402 ± 0.025 | **0.139 ± 0.046** | 0.964 ± 0.970 | 0.792 ± 0.774 |
| bin_batched_outer_product_compact_j16_k16_o64_t64 | 0.166 ± 0.015 | **0.143 ± 0.013** | 0.245 ± 0.043 | 0.996 ± 0.315 | 0.690 ± 0.323 |
| bin_batched_outer_product_noncompact_j16_k16_o64_t64 | 0.218 ± 0.028 | **0.160 ± 0.008** | 0.221 ± 0.013 | 0.647 ± 0.274 | 1.111 ± 0.361 |
| bin_elementwise_mul_2048x2048 | 2.485 ± 0.657 | **2.120 ± 0.255** | 2.864 ± 0.365 | 3.765 ± 0.403 | 2.496 ± 0.488 |
| bin_elementwise_mul_512x512 | 0.133 ± 0.063 | **0.069 ± 0.015** | 0.119 ± 0.010 | 0.712 ± 0.294 | 0.072 ± 0.005 |
| bin_matmul_1024 | 20.300 ± 1.548 | 17.411 ± 1.462 | **14.557 ± 0.406** | 34.308 ± 6.414 | 29.548 ± 2.696 |
| bin_matmul_256 | 0.500 ± 0.010 | 0.438 ± 0.016 | **0.132 ± 0.005** | 1.035 ± 0.281 | 3.927 ± 2.396 |
| bin_omeinsum_batched_matmul_8x8_batch_4 | 0.007 ± 0.001 | **0.004 ± 0.000** | 0.018 ± 0.001 | 0.150 ± 0.127 | 0.009 ± 0.002 |
| bin_omeinsum_high_d_12x12_contract_4_batch_4 | **0.022 ± 0.000** | 0.025 ± 0.005 | 0.079 ± 0.005 | 0.203 ± 0.035 | 0.071 ± 0.004 |
| bin_omeinsum_matmul_10x10 | 0.014 ± 0.003 | **0.009 ± 0.000** | 0.017 ± 0.002 | 0.201 ± 0.023 | 0.016 ± 0.001 |
| bin_outer_product_4096 | 2.751 ± 0.592 | **2.521 ± 0.514** | 3.215 ± 0.210 | 3.077 ± 0.252 | 224.696 ± 17.632 |
| bin_permuted_r4_abcd_dbef_acef_d32 | 59.586 ± 12.577 | 42.892 ± 3.944 | **11.054 ± 0.431** | 29.378 ± 9.024 | 32.595 ± 6.515 |
| gm_queen5_5_3.wcsp | 2776.754 ± 994.538 | 4961.114 ± 549.963 | **2640.001 ± 426.468** | 4896.947 ± 257.280 | 8786.343 ± 2846.854 |
| lm_batch_likelihood_brackets_4_4d | 29.026 ± 5.109 | 25.518 ± 1.995 | **20.994 ± 5.457** | 23.895 ± 4.597 | 74.767 ± 23.374 |
| lm_batch_likelihood_sentence_3_12d | 61.594 ± 10.732 | 65.322 ± 8.288 | **38.738 ± 7.538** | 44.632 ± 7.022 | 160.435 ± 73.094 |
| lm_batch_likelihood_sentence_4_4d | 25.845 ± 5.003 | 27.151 ± 4.660 | **18.688 ± 5.413** | 27.991 ± 12.582 | 78.751 ± 45.597 |
| nary_matmul_chain_64 | 0.128 ± 0.034 | 0.090 ± 0.028 | **0.025 ± 0.001** | 0.132 ± 0.024 | 0.072 ± 0.012 |
| str_matrix_chain_multiplication_100 | 16.368 ± 5.092 | 14.895 ± 3.945 | **5.595 ± 0.297** | 16.701 ± 7.148 | 265.214 ± 47.521 |
| str_mps_varying_inner_product_200 | 38.302 ± 8.880 | 38.593 ± 8.304 | **9.295 ± 1.579** | 19.518 ± 5.158 | 29.838 ± 13.979 |
| str_nw_mera_closed_120 | 1336.775 ± 289.048 | 1275.892 ± 104.454 | **366.585 ± 87.154** | 572.956 ± 82.341 | 1089.953 ± 150.797 |
| str_nw_mera_open_26 | 729.598 ± 88.740 | 971.400 ± 210.235 | **237.055 ± 88.865** | 488.196 ± 246.444 | 1014.028 ± 240.085 |
| tensornetwork_permutation_focus_step409_316 | **126.187 ± 22.033** | 172.087 ± 13.371 | 179.978 ± 6.660 | 261.454 ± 82.003 | 468.463 ± 140.727 |
| tensornetwork_permutation_light_415 | 141.138 ± 35.413 | 189.532 ± 26.343 | **136.746 ± 21.622** | 221.413 ± 23.336 | 456.842 ± 123.407 |

##### Strategy: opt_size

Median ± IQR (ms). JULIA_NUM_THREADS=4, OMP_NUM_THREADS=4, RAYON_NUM_THREADS=4.

| Instance | tenferro-rs trace mode (ms) | tenferro-rs eager mode (ms) | PyTorch Python (ms) | JAX Python (XLA CPU dot) (ms) | OMEinsum.jl OpenBLAS (ms) |
|---|---:|---:|---:|---:|---:|
| bin_batched_matmul_b32_m128_n128_k128 | 3.443 ± 0.294 | 2.469 ± 0.327 | **0.756 ± 0.063** | 2.919 ± 1.456 | 86.040 ± 21.465 |
| bin_batched_matmul_b32_m64_n64_k64 | 0.506 ± 0.023 | 0.402 ± 0.025 | **0.139 ± 0.046** | 0.964 ± 0.970 | 0.792 ± 0.774 |
| bin_batched_outer_product_compact_j16_k16_o64_t64 | 0.166 ± 0.015 | **0.143 ± 0.013** | 0.245 ± 0.043 | 0.996 ± 0.315 | 0.690 ± 0.323 |
| bin_batched_outer_product_noncompact_j16_k16_o64_t64 | 0.218 ± 0.028 | **0.160 ± 0.008** | 0.221 ± 0.013 | 0.647 ± 0.274 | 1.111 ± 0.361 |
| bin_elementwise_mul_2048x2048 | 2.485 ± 0.657 | **2.120 ± 0.255** | 2.864 ± 0.365 | 3.765 ± 0.403 | 2.496 ± 0.488 |
| bin_elementwise_mul_512x512 | 0.133 ± 0.063 | **0.069 ± 0.015** | 0.119 ± 0.010 | 0.712 ± 0.294 | 0.072 ± 0.005 |
| bin_matmul_1024 | 20.300 ± 1.548 | 17.411 ± 1.462 | **14.557 ± 0.406** | 34.308 ± 6.414 | 29.548 ± 2.696 |
| bin_matmul_256 | 0.500 ± 0.010 | 0.438 ± 0.016 | **0.132 ± 0.005** | 1.035 ± 0.281 | 3.927 ± 2.396 |
| bin_omeinsum_batched_matmul_8x8_batch_4 | 0.007 ± 0.001 | **0.004 ± 0.000** | 0.018 ± 0.001 | 0.150 ± 0.127 | 0.009 ± 0.002 |
| bin_omeinsum_high_d_12x12_contract_4_batch_4 | **0.022 ± 0.000** | 0.025 ± 0.005 | 0.079 ± 0.005 | 0.203 ± 0.035 | 0.071 ± 0.004 |
| bin_omeinsum_matmul_10x10 | 0.014 ± 0.003 | **0.009 ± 0.000** | 0.017 ± 0.002 | 0.201 ± 0.023 | 0.016 ± 0.001 |
| bin_outer_product_4096 | 2.751 ± 0.592 | **2.521 ± 0.514** | 3.215 ± 0.210 | 3.077 ± 0.252 | 224.696 ± 17.632 |
| bin_permuted_r4_abcd_dbef_acef_d32 | 59.586 ± 12.577 | 42.892 ± 3.944 | **11.054 ± 0.431** | 29.378 ± 9.024 | 32.595 ± 6.515 |
| gm_queen5_5_3.wcsp | 903.782 ± 281.491 | 1110.370 ± 126.314 | **579.237 ± 83.505** | 664.561 ± 149.107 | 1792.859 ± 359.126 |
| lm_batch_likelihood_brackets_4_4d | 14.929 ± 1.023 | 23.403 ± 0.656 | **14.815 ± 4.162** | 17.116 ± 1.362 | 111.139 ± 49.902 |
| lm_batch_likelihood_sentence_3_12d | 42.439 ± 8.489 | 74.008 ± 30.533 | **28.013 ± 3.653** | 31.755 ± 5.392 | 142.421 ± 42.002 |
| lm_batch_likelihood_sentence_4_4d | 20.674 ± 2.298 | 42.810 ± 12.557 | **13.487 ± 0.452** | 14.778 ± 2.235 | 114.993 ± 37.705 |
| nary_matmul_chain_64 | 0.128 ± 0.034 | 0.090 ± 0.028 | **0.025 ± 0.001** | 0.132 ± 0.024 | 0.072 ± 0.012 |
| str_matrix_chain_multiplication_100 | 14.570 ± 4.353 | 18.063 ± 6.044 | **5.084 ± 0.207** | 13.888 ± 5.148 | 293.964 ± 264.521 |
| str_mps_varying_inner_product_200 | 42.947 ± 4.240 | 46.976 ± 1.784 | **10.163 ± 0.279** | 21.776 ± 1.823 | 24.188 ± 17.084 |
| str_nw_mera_closed_120 | 1188.430 ± 119.033 | 1225.841 ± 89.827 | **278.599 ± 59.870** | 472.034 ± 34.731 | 910.964 ± 125.533 |
| str_nw_mera_open_26 | 681.244 ± 133.703 | 905.512 ± 71.465 | **251.351 ± 21.741** | 438.064 ± 106.810 | 1003.259 ± 328.910 |
| tensornetwork_permutation_focus_step409_316 | **126.187 ± 22.033** | 172.087 ± 13.371 | 179.978 ± 6.660 | 261.454 ± 82.003 | 468.463 ± 140.727 |
| tensornetwork_permutation_light_415 | 141.138 ± 35.413 | 189.532 ± 26.343 | **136.746 ± 21.622** | 221.413 ± 23.336 | 456.842 ± 123.407 |
