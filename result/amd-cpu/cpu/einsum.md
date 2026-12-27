# CPU Einsum Benchmark Results

- Target profile: `amd-cpu`
- tenferro-rs commit: `4a9a7fdca885c1717fdf5a7c7c6246920e796dcd`
- Benchmark commit: `b209ae155cfd415b2b0c69c17f67ece24b51fc35`

Generated from the explicit runs below; each section retains its own provenance and thread settings.

## Threads: 1

Source report: `data/results/amd-cpu/cpu/einsum/20261227_175235/report.md`.


- Suite: `cpu/einsum`
- Target profile: `amd-cpu`
- Suite file: `benchmarks/cpu/einsum.yaml`
- Run metadata: `data/results/amd-cpu/cpu/einsum/20261227_175235/run.yaml`
- Timestamp: `2026-12-27T17:52:35.196798+00:00`

Latest run: `./scripts/run_all.sh 1`.

This file is generated from one suite run under `data/results/amd-cpu/cpu/einsum/20261227_175235`.

- tenferro-rs commit: `4a9a7fdca885c1717fdf5a7c7c6246920e796dcd`

### CPU Information

- Model: `AMD EPYC 7763 64-Core Processor`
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

- `data/results/amd-cpu/cpu/einsum/20261227_175235/jax_cpu_t1_20261227_175235.log`
- `data/results/amd-cpu/cpu/einsum/20261227_175235/julia_omeinsum_t1_20261227_175235.log`
- `data/results/amd-cpu/cpu/einsum/20261227_175235/pytorch_cpu_t1_20261227_175235.log`
- `data/results/amd-cpu/cpu/einsum/20261227_175235/tenferro_eager_t1_20261227_175235.log`
- `data/results/amd-cpu/cpu/einsum/20261227_175235/tenferro_trace_t1_20261227_175235.log`

##### Strategy: opt_flops

Median ± IQR (ms). JULIA_NUM_THREADS=1, OMP_NUM_THREADS=1, RAYON_NUM_THREADS=1.

| Instance | tenferro-rs trace mode (ms) | tenferro-rs eager mode (ms) | PyTorch Python (ms) | JAX Python (XLA CPU dot) (ms) | OMEinsum.jl OpenBLAS (ms) |
|---|---:|---:|---:|---:|---:|
| bin_batched_matmul_b32_m128_n128_k128 | 2.937 ± 0.061 | **2.907 ± 0.010** | 4.263 ± 0.255 | 4.566 ± 0.298 | 9.556 ± 3.232 |
| bin_batched_matmul_b32_m64_n64_k64 | 0.418 ± 0.032 | **0.406 ± 0.014** | 0.661 ± 0.013 | 0.852 ± 0.056 | 0.919 ± 1.194 |
| bin_batched_outer_product_compact_j16_k16_o64_t64 | 0.739 ± 0.015 | 0.738 ± 0.003 | **0.203 ± 0.008** | 0.795 ± 0.067 | 3.913 ± 2.035 |
| bin_batched_outer_product_noncompact_j16_k16_o64_t64 | 0.981 ± 0.019 | 0.740 ± 0.003 | **0.205 ± 0.022** | 0.774 ± 0.086 | 5.375 ± 8.609 |
| bin_elementwise_mul_2048x2048 | **1.918 ± 0.172** | 2.012 ± 0.078 | 16.545 ± 0.193 | 18.278 ± 0.523 | 18.683 ± 4.399 |
| bin_elementwise_mul_512x512 | 0.124 ± 0.003 | **0.120 ± 0.001** | 0.145 ± 0.005 | 0.381 ± 0.062 | 0.189 ± 0.728 |
| bin_matmul_1024 | **48.602 ± 0.554** | 48.713 ± 0.474 | 59.835 ± 0.506 | 63.527 ± 3.163 | 73.916 ± 12.043 |
| bin_matmul_256 | **0.750 ± 0.008** | 0.756 ± 0.008 | 1.342 ± 0.018 | 1.241 ± 0.034 | 1.302 ± 0.189 |
| bin_omeinsum_batched_matmul_8x8_batch_4 | 0.009 ± 0.000 | **0.005 ± 0.000** | 0.037 ± 0.005 | 0.198 ± 0.021 | 0.013 ± 0.003 |
| bin_omeinsum_high_d_12x12_contract_4_batch_4 | 0.029 ± 0.001 | **0.027 ± 0.001** | 0.148 ± 0.013 | 0.276 ± 0.042 | 0.069 ± 0.040 |
| bin_omeinsum_matmul_10x10 | 0.013 ± 0.000 | **0.006 ± 0.000** | 0.036 ± 0.003 | 0.181 ± 0.032 | 0.025 ± 0.002 |
| bin_outer_product_4096 | 64.490 ± 0.512 | 64.041 ± 0.571 | **55.585 ± 0.444** | 56.314 ± 1.509 | 313.879 ± 250.607 |
| bin_permuted_r4_abcd_dbef_acef_d32 | **48.897 ± 0.286** | 49.121 ± 0.329 | 60.859 ± 0.416 | 66.255 ± 3.197 | 72.682 ± 9.050 |
| gm_queen5_5_3.wcsp | 6147.953 ± 37.979 | **5556.589 ± 46.863** | 6235.294 ± 41.797 | 8081.024 ± 35.512 | 9146.038 ± 104.466 |
| lm_batch_likelihood_brackets_4_4d | 24.244 ± 0.284 | 31.164 ± 1.003 | 35.328 ± 1.155 | **15.537 ± 0.749** | 33.456 ± 22.544 |
| lm_batch_likelihood_sentence_3_12d | **53.467 ± 0.655** | 89.941 ± 2.809 | 107.843 ± 0.896 | 97.714 ± 3.005 | 77.424 ± 6.487 |
| lm_batch_likelihood_sentence_4_4d | 28.818 ± 0.388 | 33.765 ± 0.904 | 37.294 ± 1.513 | **16.458 ± 0.508** | 35.144 ± 2.508 |
| nary_matmul_chain_64 | 0.040 ± 0.001 | **0.031 ± 0.000** | 0.077 ± 0.004 | 0.195 ± 0.010 | 0.121 ± 0.043 |
| str_matrix_chain_multiplication_100 | **11.430 ± 0.312** | 11.961 ± 0.352 | 15.875 ± 0.188 | 15.240 ± 0.749 | 16.608 ± 0.408 |
| str_mps_varying_inner_product_200 | **13.284 ± 0.322** | 14.440 ± 0.259 | 26.041 ± 0.527 | 23.836 ± 0.432 | 25.368 ± 1.448 |
| str_nw_mera_closed_120 | **1328.230 ± 6.304** | 1411.587 ± 8.402 | 1945.195 ± 9.745 | 2500.902 ± 14.412 | 1856.179 ± 22.610 |
| str_nw_mera_open_26 | **1081.260 ± 4.466** | 1481.436 ± 4.842 | 1235.676 ± 7.881 | 1980.940 ± 6.817 | 1605.736 ± 16.382 |
| tensornetwork_permutation_focus_step409_316 | **295.501 ± 2.414** | 418.919 ± 6.267 | 907.917 ± 4.988 | 954.222 ± 187.939 | 577.899 ± 38.039 |
| tensornetwork_permutation_light_415 | **289.473 ± 4.596** | 356.680 ± 4.066 | 871.301 ± 2.887 | 765.557 ± 39.643 | 573.374 ± 65.765 |

##### Strategy: opt_size

Median ± IQR (ms). JULIA_NUM_THREADS=1, OMP_NUM_THREADS=1, RAYON_NUM_THREADS=1.

| Instance | tenferro-rs trace mode (ms) | tenferro-rs eager mode (ms) | PyTorch Python (ms) | JAX Python (XLA CPU dot) (ms) | OMEinsum.jl OpenBLAS (ms) |
|---|---:|---:|---:|---:|---:|
| bin_batched_matmul_b32_m128_n128_k128 | 2.937 ± 0.061 | **2.907 ± 0.010** | 4.263 ± 0.255 | 4.566 ± 0.298 | 9.556 ± 3.232 |
| bin_batched_matmul_b32_m64_n64_k64 | 0.418 ± 0.032 | **0.406 ± 0.014** | 0.661 ± 0.013 | 0.852 ± 0.056 | 0.919 ± 1.194 |
| bin_batched_outer_product_compact_j16_k16_o64_t64 | 0.739 ± 0.015 | 0.738 ± 0.003 | **0.203 ± 0.008** | 0.795 ± 0.067 | 3.913 ± 2.035 |
| bin_batched_outer_product_noncompact_j16_k16_o64_t64 | 0.981 ± 0.019 | 0.740 ± 0.003 | **0.205 ± 0.022** | 0.774 ± 0.086 | 5.375 ± 8.609 |
| bin_elementwise_mul_2048x2048 | **1.918 ± 0.172** | 2.012 ± 0.078 | 16.545 ± 0.193 | 18.278 ± 0.523 | 18.683 ± 4.399 |
| bin_elementwise_mul_512x512 | 0.124 ± 0.003 | **0.120 ± 0.001** | 0.145 ± 0.005 | 0.381 ± 0.062 | 0.189 ± 0.728 |
| bin_matmul_1024 | **48.602 ± 0.554** | 48.713 ± 0.474 | 59.835 ± 0.506 | 63.527 ± 3.163 | 73.916 ± 12.043 |
| bin_matmul_256 | **0.750 ± 0.008** | 0.756 ± 0.008 | 1.342 ± 0.018 | 1.241 ± 0.034 | 1.302 ± 0.189 |
| bin_omeinsum_batched_matmul_8x8_batch_4 | 0.009 ± 0.000 | **0.005 ± 0.000** | 0.037 ± 0.005 | 0.198 ± 0.021 | 0.013 ± 0.003 |
| bin_omeinsum_high_d_12x12_contract_4_batch_4 | 0.029 ± 0.001 | **0.027 ± 0.001** | 0.148 ± 0.013 | 0.276 ± 0.042 | 0.069 ± 0.040 |
| bin_omeinsum_matmul_10x10 | 0.013 ± 0.000 | **0.006 ± 0.000** | 0.036 ± 0.003 | 0.181 ± 0.032 | 0.025 ± 0.002 |
| bin_outer_product_4096 | 64.490 ± 0.512 | 64.041 ± 0.571 | **55.585 ± 0.444** | 56.314 ± 1.509 | 313.879 ± 250.607 |
| bin_permuted_r4_abcd_dbef_acef_d32 | **48.897 ± 0.286** | 49.121 ± 0.329 | 60.859 ± 0.416 | 66.255 ± 3.197 | 72.682 ± 9.050 |
| gm_queen5_5_3.wcsp | **2211.173 ± 18.915** | 2217.797 ± 9.817 | 2449.304 ± 49.235 | 2787.287 ± 26.072 | 3281.694 ± 82.796 |
| lm_batch_likelihood_brackets_4_4d | 27.772 ± 0.394 | 30.122 ± 0.731 | 36.387 ± 0.483 | **23.072 ± 0.795** | 35.158 ± 34.319 |
| lm_batch_likelihood_sentence_3_12d | **57.408 ± 0.993** | 114.540 ± 0.981 | 66.291 ± 0.476 | 126.569 ± 2.715 | 83.743 ± 34.648 |
| lm_batch_likelihood_sentence_4_4d | 27.567 ± 2.022 | 34.502 ± 0.735 | 37.883 ± 0.628 | **16.703 ± 0.474** | 37.685 ± 33.237 |
| nary_matmul_chain_64 | 0.040 ± 0.001 | **0.031 ± 0.000** | 0.077 ± 0.004 | 0.195 ± 0.010 | 0.121 ± 0.043 |
| str_matrix_chain_multiplication_100 | **13.141 ± 0.571** | 13.195 ± 0.166 | 15.865 ± 0.242 | 15.020 ± 0.241 | 16.601 ± 0.854 |
| str_mps_varying_inner_product_200 | **14.567 ± 0.099** | 15.478 ± 0.267 | 25.772 ± 0.190 | 23.946 ± 0.770 | 25.197 ± 7.943 |
| str_nw_mera_closed_120 | 1338.287 ± 7.531 | **1279.448 ± 15.092** | 1553.305 ± 6.368 | 2033.726 ± 10.998 | 1486.651 ± 35.202 |
| str_nw_mera_open_26 | **1076.524 ± 4.628** | 1491.774 ± 13.626 | 1272.260 ± 6.592 | 2022.662 ± 21.496 | 1619.578 ± 28.520 |
| tensornetwork_permutation_focus_step409_316 | **295.501 ± 2.414** | 418.919 ± 6.267 | 907.917 ± 4.988 | 954.222 ± 187.939 | 577.899 ± 38.039 |
| tensornetwork_permutation_light_415 | **289.473 ± 4.596** | 356.680 ± 4.066 | 871.301 ± 2.887 | 765.557 ± 39.643 | 573.374 ± 65.765 |

## Threads: 4

Source report: `data/results/amd-cpu/cpu/einsum/20261227_183414/report.md`.


- Suite: `cpu/einsum`
- Target profile: `amd-cpu`
- Suite file: `benchmarks/cpu/einsum.yaml`
- Run metadata: `data/results/amd-cpu/cpu/einsum/20261227_183414/run.yaml`
- Timestamp: `2026-12-27T18:34:14.869683+00:00`

Latest run: `./scripts/run_all.sh 4`.

This file is generated from one suite run under `data/results/amd-cpu/cpu/einsum/20261227_183414`.

- tenferro-rs commit: `4a9a7fdca885c1717fdf5a7c7c6246920e796dcd`

### CPU Information

- Model: `AMD EPYC 7763 64-Core Processor`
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

- `data/results/amd-cpu/cpu/einsum/20261227_183414/jax_cpu_t4_20261227_183414.log`
- `data/results/amd-cpu/cpu/einsum/20261227_183414/julia_omeinsum_t4_20261227_183414.log`
- `data/results/amd-cpu/cpu/einsum/20261227_183414/pytorch_cpu_t4_20261227_183414.log`
- `data/results/amd-cpu/cpu/einsum/20261227_183414/tenferro_eager_t4_20261227_183414.log`
- `data/results/amd-cpu/cpu/einsum/20261227_183414/tenferro_trace_t4_20261227_183414.log`

##### Strategy: opt_flops

Median ± IQR (ms). JULIA_NUM_THREADS=4, OMP_NUM_THREADS=4, RAYON_NUM_THREADS=4.

| Instance | tenferro-rs trace mode (ms) | tenferro-rs eager mode (ms) | PyTorch Python (ms) | JAX Python (XLA CPU dot) (ms) | OMEinsum.jl OpenBLAS (ms) |
|---|---:|---:|---:|---:|---:|
| bin_batched_matmul_b32_m128_n128_k128 | 1.567 ± 0.012 | **1.561 ± 0.026** | 2.327 ± 0.105 | 2.943 ± 0.560 | 12.474 ± 2.923 |
| bin_batched_matmul_b32_m64_n64_k64 | 0.257 ± 0.015 | **0.251 ± 0.015** | 0.380 ± 0.007 | 0.835 ± 0.025 | 0.933 ± 1.156 |
| bin_batched_outer_product_compact_j16_k16_o64_t64 | 0.737 ± 0.068 | 0.858 ± 0.026 | **0.209 ± 0.016** | 0.485 ± 0.040 | 3.867 ± 2.058 |
| bin_batched_outer_product_noncompact_j16_k16_o64_t64 | 0.301 ± 0.013 | 0.861 ± 0.013 | **0.213 ± 0.045** | 0.448 ± 0.036 | 6.947 ± 5.242 |
| bin_elementwise_mul_2048x2048 | 0.885 ± 0.067 | **0.848 ± 0.054** | 5.794 ± 0.175 | 9.359 ± 0.098 | 18.423 ± 0.552 |
| bin_elementwise_mul_512x512 | 0.145 ± 0.007 | 0.141 ± 0.005 | **0.140 ± 0.045** | 0.390 ± 0.032 | 0.161 ± 0.728 |
| bin_matmul_1024 | 32.430 ± 0.209 | **22.789 ± 0.091** | 35.701 ± 0.388 | 36.065 ± 0.601 | 56.999 ± 9.670 |
| bin_matmul_256 | **0.391 ± 0.019** | 0.480 ± 0.016 | 0.864 ± 0.008 | 0.857 ± 0.048 | 0.966 ± 0.027 |
| bin_omeinsum_batched_matmul_8x8_batch_4 | 0.014 ± 0.000 | **0.009 ± 0.000** | 0.054 ± 0.007 | 0.267 ± 0.024 | 0.013 ± 0.002 |
| bin_omeinsum_high_d_12x12_contract_4_batch_4 | 0.046 ± 0.003 | **0.040 ± 0.003** | 0.226 ± 0.025 | 0.315 ± 0.036 | 0.083 ± 0.029 |
| bin_omeinsum_matmul_10x10 | 0.018 ± 0.001 | **0.010 ± 0.000** | 0.050 ± 0.007 | 0.191 ± 0.013 | 0.026 ± 0.001 |
| bin_outer_product_4096 | 23.783 ± 0.438 | 23.873 ± 0.494 | **18.583 ± 0.360** | 35.554 ± 1.322 | 305.647 ± 34.122 |
| bin_permuted_r4_abcd_dbef_acef_d32 | **23.720 ± 0.099** | 23.951 ± 0.208 | 30.405 ± 0.555 | 39.510 ± 4.104 | 47.156 ± 19.522 |
| gm_queen5_5_3.wcsp | 3104.872 ± 26.376 | 3952.761 ± 36.568 | **2652.990 ± 23.697** | 5391.536 ± 98.955 | 8683.197 ± 182.458 |
| lm_batch_likelihood_brackets_4_4d | 17.522 ± 0.395 | 22.957 ± 0.341 | **17.186 ± 0.607** | 23.661 ± 1.848 | 38.751 ± 26.050 |
| lm_batch_likelihood_sentence_3_12d | **28.673 ± 0.620** | 53.283 ± 1.219 | 33.973 ± 1.098 | 57.422 ± 7.877 | 72.128 ± 14.846 |
| lm_batch_likelihood_sentence_4_4d | 20.060 ± 0.389 | 23.661 ± 0.375 | **18.282 ± 0.196** | 23.717 ± 1.150 | 47.712 ± 14.777 |
| nary_matmul_chain_64 | 0.052 ± 0.001 | **0.048 ± 0.000** | 0.093 ± 0.046 | 0.278 ± 0.016 | 0.142 ± 0.047 |
| str_matrix_chain_multiplication_100 | **6.364 ± 0.109** | 7.506 ± 0.259 | 10.880 ± 0.097 | 15.332 ± 0.925 | 14.861 ± 14.430 |
| str_mps_varying_inner_product_200 | **24.495 ± 0.416** | 27.401 ± 1.411 | 26.810 ± 0.887 | 30.704 ± 1.206 | 32.558 ± 3.474 |
| str_nw_mera_closed_120 | **694.515 ± 7.484** | 750.039 ± 23.401 | 946.591 ± 10.358 | 1178.528 ± 26.692 | 1242.072 ± 63.379 |
| str_nw_mera_open_26 | 629.833 ± 11.915 | 724.559 ± 11.358 | **585.592 ± 15.804** | 931.708 ± 18.008 | 1233.354 ± 48.297 |
| tensornetwork_permutation_focus_step409_316 | **183.864 ± 1.198** | 199.224 ± 1.713 | 348.295 ± 172.176 | 422.569 ± 98.117 | 541.199 ± 26.299 |
| tensornetwork_permutation_light_415 | 183.901 ± 1.328 | **162.266 ± 1.332** | 341.696 ± 4.382 | 440.687 ± 67.470 | 538.127 ± 58.039 |

##### Strategy: opt_size

Median ± IQR (ms). JULIA_NUM_THREADS=4, OMP_NUM_THREADS=4, RAYON_NUM_THREADS=4.

| Instance | tenferro-rs trace mode (ms) | tenferro-rs eager mode (ms) | PyTorch Python (ms) | JAX Python (XLA CPU dot) (ms) | OMEinsum.jl OpenBLAS (ms) |
|---|---:|---:|---:|---:|---:|
| bin_batched_matmul_b32_m128_n128_k128 | 1.567 ± 0.012 | **1.561 ± 0.026** | 2.327 ± 0.105 | 2.943 ± 0.560 | 12.474 ± 2.923 |
| bin_batched_matmul_b32_m64_n64_k64 | 0.257 ± 0.015 | **0.251 ± 0.015** | 0.380 ± 0.007 | 0.835 ± 0.025 | 0.933 ± 1.156 |
| bin_batched_outer_product_compact_j16_k16_o64_t64 | 0.737 ± 0.068 | 0.858 ± 0.026 | **0.209 ± 0.016** | 0.485 ± 0.040 | 3.867 ± 2.058 |
| bin_batched_outer_product_noncompact_j16_k16_o64_t64 | 0.301 ± 0.013 | 0.861 ± 0.013 | **0.213 ± 0.045** | 0.448 ± 0.036 | 6.947 ± 5.242 |
| bin_elementwise_mul_2048x2048 | 0.885 ± 0.067 | **0.848 ± 0.054** | 5.794 ± 0.175 | 9.359 ± 0.098 | 18.423 ± 0.552 |
| bin_elementwise_mul_512x512 | 0.145 ± 0.007 | 0.141 ± 0.005 | **0.140 ± 0.045** | 0.390 ± 0.032 | 0.161 ± 0.728 |
| bin_matmul_1024 | 32.430 ± 0.209 | **22.789 ± 0.091** | 35.701 ± 0.388 | 36.065 ± 0.601 | 56.999 ± 9.670 |
| bin_matmul_256 | **0.391 ± 0.019** | 0.480 ± 0.016 | 0.864 ± 0.008 | 0.857 ± 0.048 | 0.966 ± 0.027 |
| bin_omeinsum_batched_matmul_8x8_batch_4 | 0.014 ± 0.000 | **0.009 ± 0.000** | 0.054 ± 0.007 | 0.267 ± 0.024 | 0.013 ± 0.002 |
| bin_omeinsum_high_d_12x12_contract_4_batch_4 | 0.046 ± 0.003 | **0.040 ± 0.003** | 0.226 ± 0.025 | 0.315 ± 0.036 | 0.083 ± 0.029 |
| bin_omeinsum_matmul_10x10 | 0.018 ± 0.001 | **0.010 ± 0.000** | 0.050 ± 0.007 | 0.191 ± 0.013 | 0.026 ± 0.001 |
| bin_outer_product_4096 | 23.783 ± 0.438 | 23.873 ± 0.494 | **18.583 ± 0.360** | 35.554 ± 1.322 | 305.647 ± 34.122 |
| bin_permuted_r4_abcd_dbef_acef_d32 | **23.720 ± 0.099** | 23.951 ± 0.208 | 30.405 ± 0.555 | 39.510 ± 4.104 | 47.156 ± 19.522 |
| gm_queen5_5_3.wcsp | **1027.816 ± 8.801** | 1101.850 ± 5.464 | 1111.434 ± 17.165 | 1865.878 ± 30.280 | 3027.210 ± 49.648 |
| lm_batch_likelihood_brackets_4_4d | **17.963 ± 0.302** | 21.198 ± 0.481 | 18.440 ± 0.230 | 23.336 ± 1.756 | 48.618 ± 42.686 |
| lm_batch_likelihood_sentence_3_12d | **28.959 ± 0.609** | 60.457 ± 1.159 | 35.759 ± 0.365 | 56.792 ± 7.265 | 86.085 ± 45.539 |
| lm_batch_likelihood_sentence_4_4d | **16.592 ± 0.489** | 22.146 ± 0.522 | 18.715 ± 0.351 | 23.371 ± 1.399 | 47.812 ± 25.518 |
| nary_matmul_chain_64 | 0.052 ± 0.001 | **0.048 ± 0.000** | 0.093 ± 0.046 | 0.278 ± 0.016 | 0.142 ± 0.047 |
| str_matrix_chain_multiplication_100 | **6.736 ± 0.090** | 8.261 ± 0.252 | 10.956 ± 0.299 | 15.831 ± 1.986 | 15.223 ± 1.222 |
| str_mps_varying_inner_product_200 | 28.300 ± 0.561 | 30.946 ± 0.493 | 28.365 ± 0.283 | 31.879 ± 0.721 | **24.922 ± 5.625** |
| str_nw_mera_closed_120 | 724.838 ± 8.578 | **669.340 ± 9.007** | 762.702 ± 13.220 | 981.387 ± 8.297 | 943.833 ± 38.925 |
| str_nw_mera_open_26 | 631.474 ± 9.615 | 731.623 ± 13.001 | **589.845 ± 9.377** | 959.774 ± 20.468 | 1213.088 ± 54.040 |
| tensornetwork_permutation_focus_step409_316 | **183.864 ± 1.198** | 199.224 ± 1.713 | 348.295 ± 172.176 | 422.569 ± 98.117 | 541.199 ± 26.299 |
| tensornetwork_permutation_light_415 | 183.901 ± 1.328 | **162.266 ± 1.332** | 341.696 ± 4.382 | 440.687 ± 67.470 | 538.127 ± 58.039 |
