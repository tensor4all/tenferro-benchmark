# CPU Einsum Benchmark Results

- Target profile: `mac-cpu`
- tenferro-rs commit: `d87a554ba64117525dd5c2415b373f8ebd09891c`
- Benchmark commit: `479e36e267c55c110398c706f443317b174bef93`

Generated from the explicit runs below; each section retains its own provenance and thread settings.

## Threads: 1

Source report: `data/results/mac-cpu/cpu/einsum/20261206_172308/report.md`.


- Suite: `cpu/einsum`
- Target profile: `mac-cpu`
- Suite file: `benchmarks/cpu/einsum.yaml`
- Run metadata: `data/results/mac-cpu/cpu/einsum/20261206_172308/run.yaml`
- Timestamp: `2026-12-06T17:23:08.565433+00:00`

Latest run: `./scripts/run_all.sh 1`.

This file is generated from one suite run under `data/results/mac-cpu/cpu/einsum/20261206_172308`.

- tenferro-rs commit: `d87a554ba64117525dd5c2415b373f8ebd09891c`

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

- `data/results/mac-cpu/cpu/einsum/20261206_172308/jax_cpu_t1_20261206_172308.log`
- `data/results/mac-cpu/cpu/einsum/20261206_172308/julia_omeinsum_t1_20261206_172308.log`
- `data/results/mac-cpu/cpu/einsum/20261206_172308/pytorch_cpu_t1_20261206_172308.log`
- `data/results/mac-cpu/cpu/einsum/20261206_172308/tenferro_eager_t1_20261206_172308.log`
- `data/results/mac-cpu/cpu/einsum/20261206_172308/tenferro_trace_t1_20261206_172308.log`

##### Strategy: opt_flops

Median ± IQR (ms). JULIA_NUM_THREADS=1, OMP_NUM_THREADS=1, RAYON_NUM_THREADS=1.

| Instance | tenferro-rs trace mode (ms) | tenferro-rs eager mode (ms) | PyTorch Python (ms) | JAX Python (XLA CPU dot) (ms) | OMEinsum.jl OpenBLAS (ms) |
|---|---:|---:|---:|---:|---:|
| bin_batched_matmul_b32_m128_n128_k128 | 5.005 ± 0.680 | 4.146 ± 1.114 | **0.810 ± 0.166** | 4.418 ± 0.158 | 4.854 ± 2.175 |
| bin_batched_matmul_b32_m64_n64_k64 | 0.781 ± 0.251 | 0.562 ± 0.098 | **0.130 ± 0.002** | 0.783 ± 0.118 | 1.562 ± 2.162 |
| bin_batched_outer_product_compact_j16_k16_o64_t64 | 0.281 ± 0.033 | **0.252 ± 0.321** | 0.285 ± 0.067 | 0.486 ± 0.050 | 1.104 ± 0.841 |
| bin_batched_outer_product_noncompact_j16_k16_o64_t64 | 1.066 ± 0.274 | 0.380 ± 0.368 | **0.220 ± 0.048** | 0.508 ± 0.055 | 2.623 ± 5.595 |
| bin_elementwise_mul_2048x2048 | 3.460 ± 1.175 | 2.501 ± 1.891 | **2.398 ± 0.420** | 3.314 ± 0.194 | 3.705 ± 1.552 |
| bin_elementwise_mul_512x512 | 0.088 ± 0.020 | 0.086 ± 0.008 | **0.082 ± 0.001** | 0.342 ± 0.056 | 0.119 ± 0.216 |
| bin_matmul_1024 | 83.706 ± 19.719 | 58.684 ± 8.930 | **13.830 ± 1.467** | 55.897 ± 3.702 | 81.004 ± 23.979 |
| bin_matmul_256 | 1.248 ± 0.950 | 0.818 ± 0.017 | **0.127 ± 0.002** | 1.198 ± 0.204 | 1.448 ± 1.107 |
| bin_omeinsum_batched_matmul_8x8_batch_4 | 0.007 ± 0.002 | **0.004 ± 0.000** | 0.018 ± 0.001 | 0.097 ± 0.010 | 0.010 ± 0.002 |
| bin_omeinsum_high_d_12x12_contract_4_batch_4 | **0.021 ± 0.007** | 0.069 ± 0.003 | 0.076 ± 0.003 | 0.162 ± 0.037 | 0.244 ± 0.078 |
| bin_omeinsum_matmul_10x10 | **0.013 ± 0.000** | 0.022 ± 0.001 | 0.016 ± 0.001 | 0.097 ± 0.085 | 0.055 ± 0.014 |
| bin_outer_product_4096 | 6.204 ± 3.160 | 4.976 ± 2.104 | 3.577 ± 0.720 | **3.319 ± 0.347** | 232.813 ± 31.866 |
| bin_permuted_r4_abcd_dbef_acef_d32 | 149.952 ± 41.656 | 120.688 ± 26.293 | **11.167 ± 0.472** | 61.424 ± 4.758 | 65.864 ± 7.885 |
| gm_queen5_5_3.wcsp | 6450.833 ± 483.049 | 5524.491 ± 527.071 | **4684.235 ± 3200.144** | 7781.410 ± 716.242 | 9222.813 ± 3766.702 |
| lm_batch_likelihood_brackets_4_4d | 45.078 ± 11.910 | 30.132 ± 7.358 | 22.470 ± 4.259 | **18.452 ± 4.319** | 22.274 ± 6.271 |
| lm_batch_likelihood_sentence_3_12d | 124.568 ± 52.014 | 92.468 ± 2.111 | **35.687 ± 3.991** | 70.191 ± 11.259 | 71.222 ± 10.324 |
| lm_batch_likelihood_sentence_4_4d | 36.047 ± 5.150 | 33.489 ± 7.046 | **19.644 ± 4.644** | 19.862 ± 3.019 | 23.637 ± 2.164 |
| nary_matmul_chain_64 | 0.037 ± 0.007 | 0.043 ± 0.007 | **0.023 ± 0.002** | 0.186 ± 0.105 | 0.137 ± 0.048 |
| str_matrix_chain_multiplication_100 | 14.885 ± 3.602 | 14.359 ± 1.289 | **5.544 ± 0.775** | 16.989 ± 3.129 | 17.477 ± 7.194 |
| str_mps_varying_inner_product_200 | 19.885 ± 10.739 | 17.894 ± 0.464 | **8.446 ± 0.916** | 19.777 ± 0.672 | 18.637 ± 2.773 |
| str_nw_mera_closed_120 | 2952.097 ± 513.477 | 2258.949 ± 339.649 | **437.322 ± 103.185** | 1848.649 ± 910.018 | 1821.130 ± 322.300 |
| str_nw_mera_open_26 | 1975.834 ± 169.983 | 1758.441 ± 88.153 | **269.585 ± 28.143** | 1387.081 ± 329.429 | 1484.152 ± 698.864 |
| tensornetwork_permutation_focus_step409_316 | 384.686 ± 70.226 | 377.830 ± 53.788 | 294.437 ± 31.197 | 586.447 ± 86.487 | **234.890 ± 52.079** |
| tensornetwork_permutation_light_415 | 371.099 ± 28.689 | 302.510 ± 21.154 | **236.517 ± 20.022** | 645.151 ± 226.848 | 241.452 ± 29.400 |

##### Strategy: opt_size

Median ± IQR (ms). JULIA_NUM_THREADS=1, OMP_NUM_THREADS=1, RAYON_NUM_THREADS=1.

| Instance | tenferro-rs trace mode (ms) | tenferro-rs eager mode (ms) | PyTorch Python (ms) | JAX Python (XLA CPU dot) (ms) | OMEinsum.jl OpenBLAS (ms) |
|---|---:|---:|---:|---:|---:|
| bin_batched_matmul_b32_m128_n128_k128 | 5.005 ± 0.680 | 4.146 ± 1.114 | **0.810 ± 0.166** | 4.418 ± 0.158 | 4.854 ± 2.175 |
| bin_batched_matmul_b32_m64_n64_k64 | 0.781 ± 0.251 | 0.562 ± 0.098 | **0.130 ± 0.002** | 0.783 ± 0.118 | 1.562 ± 2.162 |
| bin_batched_outer_product_compact_j16_k16_o64_t64 | 0.281 ± 0.033 | **0.252 ± 0.321** | 0.285 ± 0.067 | 0.486 ± 0.050 | 1.104 ± 0.841 |
| bin_batched_outer_product_noncompact_j16_k16_o64_t64 | 1.066 ± 0.274 | 0.380 ± 0.368 | **0.220 ± 0.048** | 0.508 ± 0.055 | 2.623 ± 5.595 |
| bin_elementwise_mul_2048x2048 | 3.460 ± 1.175 | 2.501 ± 1.891 | **2.398 ± 0.420** | 3.314 ± 0.194 | 3.705 ± 1.552 |
| bin_elementwise_mul_512x512 | 0.088 ± 0.020 | 0.086 ± 0.008 | **0.082 ± 0.001** | 0.342 ± 0.056 | 0.119 ± 0.216 |
| bin_matmul_1024 | 83.706 ± 19.719 | 58.684 ± 8.930 | **13.830 ± 1.467** | 55.897 ± 3.702 | 81.004 ± 23.979 |
| bin_matmul_256 | 1.248 ± 0.950 | 0.818 ± 0.017 | **0.127 ± 0.002** | 1.198 ± 0.204 | 1.448 ± 1.107 |
| bin_omeinsum_batched_matmul_8x8_batch_4 | 0.007 ± 0.002 | **0.004 ± 0.000** | 0.018 ± 0.001 | 0.097 ± 0.010 | 0.010 ± 0.002 |
| bin_omeinsum_high_d_12x12_contract_4_batch_4 | **0.021 ± 0.007** | 0.069 ± 0.003 | 0.076 ± 0.003 | 0.162 ± 0.037 | 0.244 ± 0.078 |
| bin_omeinsum_matmul_10x10 | **0.013 ± 0.000** | 0.022 ± 0.001 | 0.016 ± 0.001 | 0.097 ± 0.085 | 0.055 ± 0.014 |
| bin_outer_product_4096 | 6.204 ± 3.160 | 4.976 ± 2.104 | 3.577 ± 0.720 | **3.319 ± 0.347** | 232.813 ± 31.866 |
| bin_permuted_r4_abcd_dbef_acef_d32 | 149.952 ± 41.656 | 120.688 ± 26.293 | **11.167 ± 0.472** | 61.424 ± 4.758 | 65.864 ± 7.885 |
| gm_queen5_5_3.wcsp | 3230.452 ± 471.761 | 1855.724 ± 234.816 | **1239.642 ± 261.171** | 1761.429 ± 459.425 | 2638.171 ± 263.630 |
| lm_batch_likelihood_brackets_4_4d | 44.494 ± 11.683 | 31.091 ± 2.334 | **15.741 ± 0.676** | 16.584 ± 3.370 | 33.155 ± 35.997 |
| lm_batch_likelihood_sentence_3_12d | 122.127 ± 9.971 | 119.074 ± 12.496 | **31.255 ± 4.322** | 64.256 ± 6.154 | 94.052 ± 40.040 |
| lm_batch_likelihood_sentence_4_4d | 33.773 ± 6.917 | 43.420 ± 4.575 | 20.393 ± 2.857 | **14.862 ± 0.687** | 30.081 ± 41.157 |
| nary_matmul_chain_64 | 0.037 ± 0.007 | 0.043 ± 0.007 | **0.023 ± 0.002** | 0.186 ± 0.105 | 0.137 ± 0.048 |
| str_matrix_chain_multiplication_100 | 16.302 ± 4.313 | 18.680 ± 1.002 | **7.542 ± 2.120** | 14.254 ± 0.306 | 20.165 ± 14.922 |
| str_mps_varying_inner_product_200 | 26.121 ± 5.556 | 31.231 ± 6.899 | **13.497 ± 5.233** | 23.663 ± 1.375 | 27.516 ± 10.390 |
| str_nw_mera_closed_120 | 2738.175 ± 675.139 | 2396.668 ± 350.757 | **312.582 ± 24.196** | 1656.562 ± 242.747 | 1431.858 ± 335.648 |
| str_nw_mera_open_26 | 1852.889 ± 344.296 | 1831.660 ± 308.555 | **258.585 ± 26.018** | 1652.798 ± 389.404 | 1141.975 ± 169.894 |
| tensornetwork_permutation_focus_step409_316 | 384.686 ± 70.226 | 377.830 ± 53.788 | 294.437 ± 31.197 | 586.447 ± 86.487 | **234.890 ± 52.079** |
| tensornetwork_permutation_light_415 | 371.099 ± 28.689 | 302.510 ± 21.154 | **236.517 ± 20.022** | 645.151 ± 226.848 | 241.452 ± 29.400 |

## Threads: 4

Source report: `data/results/mac-cpu/cpu/einsum/20261206_180509/report.md`.


- Suite: `cpu/einsum`
- Target profile: `mac-cpu`
- Suite file: `benchmarks/cpu/einsum.yaml`
- Run metadata: `data/results/mac-cpu/cpu/einsum/20261206_180509/run.yaml`
- Timestamp: `2026-12-06T18:05:09.910491+00:00`

Latest run: `./scripts/run_all.sh 4`.

This file is generated from one suite run under `data/results/mac-cpu/cpu/einsum/20261206_180509`.

- tenferro-rs commit: `d87a554ba64117525dd5c2415b373f8ebd09891c`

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

- `data/results/mac-cpu/cpu/einsum/20261206_180509/jax_cpu_t4_20261206_180509.log`
- `data/results/mac-cpu/cpu/einsum/20261206_180509/julia_omeinsum_t4_20261206_180509.log`
- `data/results/mac-cpu/cpu/einsum/20261206_180509/pytorch_cpu_t4_20261206_180509.log`
- `data/results/mac-cpu/cpu/einsum/20261206_180509/tenferro_eager_t4_20261206_180509.log`
- `data/results/mac-cpu/cpu/einsum/20261206_180509/tenferro_trace_t4_20261206_180509.log`

##### Strategy: opt_flops

Median ± IQR (ms). JULIA_NUM_THREADS=4, OMP_NUM_THREADS=4, RAYON_NUM_THREADS=4.

| Instance | tenferro-rs trace mode (ms) | tenferro-rs eager mode (ms) | PyTorch Python (ms) | JAX Python (XLA CPU dot) (ms) | OMEinsum.jl OpenBLAS (ms) |
|---|---:|---:|---:|---:|---:|
| bin_batched_matmul_b32_m128_n128_k128 | 4.367 ± 1.538 | 2.518 ± 0.112 | **1.275 ± 0.615** | 3.348 ± 2.104 | 89.439 ± 13.806 |
| bin_batched_matmul_b32_m64_n64_k64 | 0.635 ± 0.104 | 0.395 ± 0.021 | **0.138 ± 0.053** | 1.624 ± 0.871 | 1.071 ± 0.990 |
| bin_batched_outer_product_compact_j16_k16_o64_t64 | 0.199 ± 0.036 | **0.148 ± 0.010** | 0.359 ± 0.242 | 0.827 ± 0.496 | 0.907 ± 0.519 |
| bin_batched_outer_product_noncompact_j16_k16_o64_t64 | 0.243 ± 0.040 | **0.132 ± 0.015** | 0.432 ± 0.331 | 1.236 ± 0.788 | 1.612 ± 2.224 |
| bin_elementwise_mul_2048x2048 | 3.035 ± 0.411 | **2.644 ± 0.400** | 2.964 ± 0.344 | 4.493 ± 0.450 | 3.052 ± 0.570 |
| bin_elementwise_mul_512x512 | 0.141 ± 0.119 | **0.056 ± 0.018** | 0.221 ± 0.188 | 0.724 ± 0.502 | 0.088 ± 0.020 |
| bin_matmul_1024 | 24.381 ± 10.154 | 29.692 ± 11.794 | **22.071 ± 5.385** | 37.452 ± 4.718 | 47.792 ± 14.951 |
| bin_matmul_256 | 0.628 ± 0.194 | 0.675 ± 0.023 | **0.138 ± 0.015** | 1.259 ± 0.519 | 4.006 ± 1.923 |
| bin_omeinsum_batched_matmul_8x8_batch_4 | 0.007 ± 0.000 | **0.005 ± 0.000** | 0.018 ± 0.004 | 0.099 ± 0.016 | 0.010 ± 0.002 |
| bin_omeinsum_high_d_12x12_contract_4_batch_4 | **0.022 ± 0.006** | 0.023 ± 0.001 | 0.078 ± 0.004 | 0.206 ± 0.011 | 0.086 ± 0.011 |
| bin_omeinsum_matmul_10x10 | **0.015 ± 0.003** | 0.023 ± 0.001 | 0.017 ± 0.003 | 0.197 ± 0.134 | 0.035 ± 0.137 |
| bin_outer_product_4096 | **3.228 ± 0.460** | 3.415 ± 0.230 | 4.388 ± 1.537 | 3.368 ± 0.306 | 222.633 ± 22.281 |
| bin_permuted_r4_abcd_dbef_acef_d32 | 51.731 ± 12.317 | 55.770 ± 9.030 | **15.399 ± 4.571** | 34.513 ± 15.637 | 41.434 ± 7.185 |
| gm_queen5_5_3.wcsp | **2591.516 ± 271.951** | 5115.843 ± 1022.387 | 3499.729 ± 188.634 | 5703.090 ± 830.171 | 10000.304 ± 2048.508 |
| lm_batch_likelihood_brackets_4_4d | **16.515 ± 0.483** | 29.842 ± 8.951 | 26.062 ± 7.364 | 24.227 ± 2.456 | 102.670 ± 45.419 |
| lm_batch_likelihood_sentence_3_12d | 39.830 ± 4.202 | 58.770 ± 10.104 | **34.099 ± 6.358** | 36.248 ± 5.028 | 134.806 ± 40.309 |
| lm_batch_likelihood_sentence_4_4d | **17.728 ± 3.698** | 24.695 ± 4.678 | 24.188 ± 6.088 | 18.238 ± 1.504 | 123.722 ± 91.375 |
| nary_matmul_chain_64 | 0.036 ± 0.005 | 0.050 ± 0.010 | **0.027 ± 0.011** | 0.170 ± 0.071 | 0.137 ± 0.128 |
| str_matrix_chain_multiplication_100 | 9.030 ± 0.488 | 11.261 ± 4.781 | **6.945 ± 1.369** | 11.566 ± 4.012 | 255.303 ± 70.428 |
| str_mps_varying_inner_product_200 | 22.098 ± 3.138 | 35.563 ± 22.051 | **12.668 ± 3.214** | 31.332 ± 13.940 | 20.453 ± 13.506 |
| str_nw_mera_closed_120 | 1142.309 ± 130.276 | 1174.283 ± 282.851 | **386.207 ± 48.593** | 716.958 ± 293.429 | 1476.948 ± 1065.274 |
| str_nw_mera_open_26 | 798.819 ± 138.227 | 777.509 ± 157.134 | **253.276 ± 19.193** | 703.010 ± 116.874 | 786.782 ± 111.805 |
| tensornetwork_permutation_focus_step409_316 | **164.934 ± 56.587** | 211.142 ± 55.767 | 179.475 ± 26.419 | 349.300 ± 39.582 | 436.854 ± 84.505 |
| tensornetwork_permutation_light_415 | **133.584 ± 19.765** | 154.712 ± 18.899 | 134.179 ± 20.237 | 283.858 ± 49.600 | 395.488 ± 35.291 |

##### Strategy: opt_size

Median ± IQR (ms). JULIA_NUM_THREADS=4, OMP_NUM_THREADS=4, RAYON_NUM_THREADS=4.

| Instance | tenferro-rs trace mode (ms) | tenferro-rs eager mode (ms) | PyTorch Python (ms) | JAX Python (XLA CPU dot) (ms) | OMEinsum.jl OpenBLAS (ms) |
|---|---:|---:|---:|---:|---:|
| bin_batched_matmul_b32_m128_n128_k128 | 4.367 ± 1.538 | 2.518 ± 0.112 | **1.275 ± 0.615** | 3.348 ± 2.104 | 89.439 ± 13.806 |
| bin_batched_matmul_b32_m64_n64_k64 | 0.635 ± 0.104 | 0.395 ± 0.021 | **0.138 ± 0.053** | 1.624 ± 0.871 | 1.071 ± 0.990 |
| bin_batched_outer_product_compact_j16_k16_o64_t64 | 0.199 ± 0.036 | **0.148 ± 0.010** | 0.359 ± 0.242 | 0.827 ± 0.496 | 0.907 ± 0.519 |
| bin_batched_outer_product_noncompact_j16_k16_o64_t64 | 0.243 ± 0.040 | **0.132 ± 0.015** | 0.432 ± 0.331 | 1.236 ± 0.788 | 1.612 ± 2.224 |
| bin_elementwise_mul_2048x2048 | 3.035 ± 0.411 | **2.644 ± 0.400** | 2.964 ± 0.344 | 4.493 ± 0.450 | 3.052 ± 0.570 |
| bin_elementwise_mul_512x512 | 0.141 ± 0.119 | **0.056 ± 0.018** | 0.221 ± 0.188 | 0.724 ± 0.502 | 0.088 ± 0.020 |
| bin_matmul_1024 | 24.381 ± 10.154 | 29.692 ± 11.794 | **22.071 ± 5.385** | 37.452 ± 4.718 | 47.792 ± 14.951 |
| bin_matmul_256 | 0.628 ± 0.194 | 0.675 ± 0.023 | **0.138 ± 0.015** | 1.259 ± 0.519 | 4.006 ± 1.923 |
| bin_omeinsum_batched_matmul_8x8_batch_4 | 0.007 ± 0.000 | **0.005 ± 0.000** | 0.018 ± 0.004 | 0.099 ± 0.016 | 0.010 ± 0.002 |
| bin_omeinsum_high_d_12x12_contract_4_batch_4 | **0.022 ± 0.006** | 0.023 ± 0.001 | 0.078 ± 0.004 | 0.206 ± 0.011 | 0.086 ± 0.011 |
| bin_omeinsum_matmul_10x10 | **0.015 ± 0.003** | 0.023 ± 0.001 | 0.017 ± 0.003 | 0.197 ± 0.134 | 0.035 ± 0.137 |
| bin_outer_product_4096 | **3.228 ± 0.460** | 3.415 ± 0.230 | 4.388 ± 1.537 | 3.368 ± 0.306 | 222.633 ± 22.281 |
| bin_permuted_r4_abcd_dbef_acef_d32 | 51.731 ± 12.317 | 55.770 ± 9.030 | **15.399 ± 4.571** | 34.513 ± 15.637 | 41.434 ± 7.185 |
| gm_queen5_5_3.wcsp | 1063.537 ± 84.734 | 1378.103 ± 202.152 | **605.649 ± 130.150** | 1315.356 ± 466.433 | 1086.213 ± 441.096 |
| lm_batch_likelihood_brackets_4_4d | 23.246 ± 15.880 | 35.394 ± 8.319 | 20.100 ± 2.865 | **17.485 ± 2.056** | 112.365 ± 36.935 |
| lm_batch_likelihood_sentence_3_12d | 60.165 ± 13.313 | 77.309 ± 11.758 | **29.765 ± 1.130** | 47.557 ± 14.222 | 150.676 ± 42.488 |
| lm_batch_likelihood_sentence_4_4d | 24.052 ± 7.745 | 40.893 ± 10.388 | **18.823 ± 1.684** | 26.352 ± 5.699 | 123.606 ± 50.999 |
| nary_matmul_chain_64 | 0.036 ± 0.005 | 0.050 ± 0.010 | **0.027 ± 0.011** | 0.170 ± 0.071 | 0.137 ± 0.128 |
| str_matrix_chain_multiplication_100 | 10.899 ± 3.950 | 18.270 ± 1.756 | **6.018 ± 0.480** | 19.018 ± 1.864 | 267.671 ± 45.506 |
| str_mps_varying_inner_product_200 | 26.827 ± 18.459 | 48.632 ± 3.749 | **14.360 ± 1.269** | 26.124 ± 2.890 | 29.161 ± 10.436 |
| str_nw_mera_closed_120 | 1192.074 ± 98.356 | 1304.152 ± 169.699 | **315.182 ± 37.085** | 618.764 ± 42.130 | 1056.724 ± 300.227 |
| str_nw_mera_open_26 | 720.088 ± 151.726 | 980.740 ± 232.819 | **252.805 ± 11.266** | 643.350 ± 118.028 | 920.348 ± 196.556 |
| tensornetwork_permutation_focus_step409_316 | **164.934 ± 56.587** | 211.142 ± 55.767 | 179.475 ± 26.419 | 349.300 ± 39.582 | 436.854 ± 84.505 |
| tensornetwork_permutation_light_415 | **133.584 ± 19.765** | 154.712 ± 18.899 | 134.179 ± 20.237 | 283.858 ± 49.600 | 395.488 ± 35.291 |
