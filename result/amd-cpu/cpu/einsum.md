# CPU Einsum Benchmark Results

- Target profile: `amd-cpu`
- tenferro-rs commit: `4a9a7fdca885c1717fdf5a7c7c6246920e796dcd`
- Benchmark commit: `9fa5e94365a4586c77fe8f49c567832a84e57972`

Generated from the explicit runs below; each section retains its own provenance and thread settings.

## Threads: 1

Source report: `data/results/amd-cpu/cpu/einsum/20261223_175158/report.md`.


- Suite: `cpu/einsum`
- Target profile: `amd-cpu`
- Suite file: `benchmarks/cpu/einsum.yaml`
- Run metadata: `data/results/amd-cpu/cpu/einsum/20261223_175158/run.yaml`
- Timestamp: `2026-12-23T17:51:58.470987+00:00`

Latest run: `./scripts/run_all.sh 1`.

This file is generated from one suite run under `data/results/amd-cpu/cpu/einsum/20261223_175158`.

- tenferro-rs commit: `4a9a7fdca885c1717fdf5a7c7c6246920e796dcd`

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
- Python platform: `Linux-7.0.0-1021-aws-x86_64-with-glibc2.39`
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

- `data/results/amd-cpu/cpu/einsum/20261223_175158/jax_cpu_t1_20261223_175158.log`
- `data/results/amd-cpu/cpu/einsum/20261223_175158/julia_omeinsum_t1_20261223_175158.log`
- `data/results/amd-cpu/cpu/einsum/20261223_175158/pytorch_cpu_t1_20261223_175158.log`
- `data/results/amd-cpu/cpu/einsum/20261223_175158/tenferro_eager_t1_20261223_175158.log`
- `data/results/amd-cpu/cpu/einsum/20261223_175158/tenferro_trace_t1_20261223_175158.log`

##### Strategy: opt_flops

Median ± IQR (ms). JULIA_NUM_THREADS=1, OMP_NUM_THREADS=1, RAYON_NUM_THREADS=1.

| Instance | tenferro-rs trace mode (ms) | tenferro-rs eager mode (ms) | PyTorch Python (ms) | JAX Python (XLA CPU dot) (ms) | OMEinsum.jl OpenBLAS (ms) |
|---|---:|---:|---:|---:|---:|
| bin_batched_matmul_b32_m128_n128_k128 | 1.464 ± 0.048 | 1.445 ± 0.052 | **1.411 ± 0.050** | 3.984 ± 0.115 | 6.365 ± 3.725 |
| bin_batched_matmul_b32_m64_n64_k64 | **0.175 ± 0.006** | **0.175 ± 0.014** | 0.231 ± 0.026 | 0.652 ± 0.032 | 0.634 ± 0.315 |
| bin_batched_outer_product_compact_j16_k16_o64_t64 | 0.440 ± 0.019 | 0.431 ± 0.022 | **0.339 ± 0.012** | 0.429 ± 0.020 | 0.622 ± 0.177 |
| bin_batched_outer_product_noncompact_j16_k16_o64_t64 | 0.736 ± 0.035 | 0.433 ± 0.038 | **0.334 ± 0.019** | 0.510 ± 0.090 | 3.679 ± 4.666 |
| bin_elementwise_mul_2048x2048 | **1.324 ± 0.032** | 1.415 ± 0.030 | 10.709 ± 0.739 | 14.624 ± 0.171 | 13.505 ± 2.946 |
| bin_elementwise_mul_512x512 | 0.219 ± 0.020 | **0.216 ± 0.014** | 0.253 ± 0.020 | 0.502 ± 0.022 | 0.240 ± 0.439 |
| bin_matmul_1024 | 22.650 ± 0.126 | 22.365 ± 0.125 | **20.787 ± 0.153** | 55.159 ± 0.679 | 51.854 ± 4.163 |
| bin_matmul_256 | 0.336 ± 0.018 | **0.329 ± 0.020** | 0.387 ± 0.032 | 1.083 ± 0.178 | 0.754 ± 0.097 |
| bin_omeinsum_batched_matmul_8x8_batch_4 | 0.009 ± 0.001 | **0.006 ± 0.002** | 0.024 ± 0.007 | 0.129 ± 0.039 | 0.008 ± 0.001 |
| bin_omeinsum_high_d_12x12_contract_4_batch_4 | 0.018 ± 0.001 | **0.017 ± 0.001** | 0.072 ± 0.002 | 0.162 ± 0.026 | 0.047 ± 0.033 |
| bin_omeinsum_matmul_10x10 | 0.007 ± 0.000 | **0.004 ± 0.001** | 0.018 ± 0.000 | 0.075 ± 0.008 | 0.014 ± 0.001 |
| bin_outer_product_4096 | 43.564 ± 0.290 | 44.220 ± 0.558 | **38.109 ± 0.493** | 41.593 ± 0.560 | 274.186 ± 33.423 |
| bin_permuted_r4_abcd_dbef_acef_d32 | **22.828 ± 0.113** | 22.836 ± 0.151 | 31.614 ± 0.502 | 61.143 ± 1.065 | 42.930 ± 4.008 |
| gm_queen5_5_3.wcsp | 4776.772 ± 23.614 | **3781.040 ± 73.169** | 4333.256 ± 49.334 | 4819.004 ± 72.119 | 6596.270 ± 66.874 |
| lm_batch_likelihood_brackets_4_4d | 16.174 ± 0.152 | 23.775 ± 0.276 | 21.279 ± 0.590 | **15.690 ± 0.097** | 26.402 ± 19.193 |
| lm_batch_likelihood_sentence_3_12d | 28.269 ± 0.246 | 87.721 ± 1.075 | **26.226 ± 0.843** | 76.393 ± 2.045 | 59.758 ± 4.106 |
| lm_batch_likelihood_sentence_4_4d | **17.718 ± 0.123** | 25.879 ± 0.316 | 23.434 ± 0.335 | 18.295 ± 0.414 | 28.881 ± 1.341 |
| nary_matmul_chain_64 | 0.027 ± 0.008 | **0.016 ± 0.001** | 0.035 ± 0.004 | 0.130 ± 0.014 | 0.046 ± 0.008 |
| str_matrix_chain_multiplication_100 | **6.058 ± 0.222** | 6.798 ± 0.243 | 6.682 ± 0.285 | 14.930 ± 0.512 | 13.683 ± 0.380 |
| str_mps_varying_inner_product_200 | **7.633 ± 0.099** | 9.520 ± 0.106 | 7.899 ± 0.255 | 21.717 ± 0.615 | 18.894 ± 3.612 |
| str_nw_mera_closed_120 | **717.302 ± 4.039** | 784.021 ± 11.406 | 1024.409 ± 6.705 | 2101.088 ± 15.773 | 1288.335 ± 38.742 |
| str_nw_mera_open_26 | **594.131 ± 4.534** | 866.651 ± 6.983 | 666.925 ± 4.933 | 1733.767 ± 26.978 | 1167.845 ± 40.438 |
| tensornetwork_permutation_focus_step409_316 | **177.189 ± 6.142** | 317.069 ± 5.883 | 454.439 ± 2.949 | 665.054 ± 21.836 | 447.082 ± 116.411 |
| tensornetwork_permutation_light_415 | **184.609 ± 4.854** | 224.478 ± 2.479 | 417.138 ± 3.605 | 692.322 ± 10.709 | 422.547 ± 6.261 |

##### Strategy: opt_size

Median ± IQR (ms). JULIA_NUM_THREADS=1, OMP_NUM_THREADS=1, RAYON_NUM_THREADS=1.

| Instance | tenferro-rs trace mode (ms) | tenferro-rs eager mode (ms) | PyTorch Python (ms) | JAX Python (XLA CPU dot) (ms) | OMEinsum.jl OpenBLAS (ms) |
|---|---:|---:|---:|---:|---:|
| bin_batched_matmul_b32_m128_n128_k128 | 1.464 ± 0.048 | 1.445 ± 0.052 | **1.411 ± 0.050** | 3.984 ± 0.115 | 6.365 ± 3.725 |
| bin_batched_matmul_b32_m64_n64_k64 | **0.175 ± 0.006** | **0.175 ± 0.014** | 0.231 ± 0.026 | 0.652 ± 0.032 | 0.634 ± 0.315 |
| bin_batched_outer_product_compact_j16_k16_o64_t64 | 0.440 ± 0.019 | 0.431 ± 0.022 | **0.339 ± 0.012** | 0.429 ± 0.020 | 0.622 ± 0.177 |
| bin_batched_outer_product_noncompact_j16_k16_o64_t64 | 0.736 ± 0.035 | 0.433 ± 0.038 | **0.334 ± 0.019** | 0.510 ± 0.090 | 3.679 ± 4.666 |
| bin_elementwise_mul_2048x2048 | **1.324 ± 0.032** | 1.415 ± 0.030 | 10.709 ± 0.739 | 14.624 ± 0.171 | 13.505 ± 2.946 |
| bin_elementwise_mul_512x512 | 0.219 ± 0.020 | **0.216 ± 0.014** | 0.253 ± 0.020 | 0.502 ± 0.022 | 0.240 ± 0.439 |
| bin_matmul_1024 | 22.650 ± 0.126 | 22.365 ± 0.125 | **20.787 ± 0.153** | 55.159 ± 0.679 | 51.854 ± 4.163 |
| bin_matmul_256 | 0.336 ± 0.018 | **0.329 ± 0.020** | 0.387 ± 0.032 | 1.083 ± 0.178 | 0.754 ± 0.097 |
| bin_omeinsum_batched_matmul_8x8_batch_4 | 0.009 ± 0.001 | **0.006 ± 0.002** | 0.024 ± 0.007 | 0.129 ± 0.039 | 0.008 ± 0.001 |
| bin_omeinsum_high_d_12x12_contract_4_batch_4 | 0.018 ± 0.001 | **0.017 ± 0.001** | 0.072 ± 0.002 | 0.162 ± 0.026 | 0.047 ± 0.033 |
| bin_omeinsum_matmul_10x10 | 0.007 ± 0.000 | **0.004 ± 0.001** | 0.018 ± 0.000 | 0.075 ± 0.008 | 0.014 ± 0.001 |
| bin_outer_product_4096 | 43.564 ± 0.290 | 44.220 ± 0.558 | **38.109 ± 0.493** | 41.593 ± 0.560 | 274.186 ± 33.423 |
| bin_permuted_r4_abcd_dbef_acef_d32 | **22.828 ± 0.113** | 22.836 ± 0.151 | 31.614 ± 0.502 | 61.143 ± 1.065 | 42.930 ± 4.008 |
| gm_queen5_5_3.wcsp | **1398.598 ± 2.786** | 1508.198 ± 13.485 | 1785.745 ± 29.027 | 1956.623 ± 23.121 | 2336.962 ± 23.640 |
| lm_batch_likelihood_brackets_4_4d | 19.002 ± 0.242 | 21.574 ± 0.639 | 20.163 ± 0.503 | **15.259 ± 0.345** | 30.221 ± 15.027 |
| lm_batch_likelihood_sentence_3_12d | 34.534 ± 0.331 | 97.225 ± 1.153 | **29.607 ± 0.886** | 69.771 ± 2.077 | 73.854 ± 60.697 |
| lm_batch_likelihood_sentence_4_4d | 17.386 ± 0.072 | 24.815 ± 0.373 | 20.579 ± 0.311 | **17.129 ± 0.477** | 29.594 ± 18.561 |
| nary_matmul_chain_64 | 0.027 ± 0.008 | **0.016 ± 0.001** | 0.035 ± 0.004 | 0.130 ± 0.014 | 0.046 ± 0.008 |
| str_matrix_chain_multiplication_100 | 7.069 ± 0.178 | 7.509 ± 0.280 | **6.779 ± 0.432** | 15.061 ± 0.247 | 13.711 ± 0.872 |
| str_mps_varying_inner_product_200 | 9.638 ± 0.312 | 10.617 ± 0.545 | **8.960 ± 0.184** | 24.726 ± 4.447 | 18.143 ± 1.656 |
| str_nw_mera_closed_120 | 691.341 ± 2.930 | **656.380 ± 8.441** | 774.750 ± 8.020 | 1749.524 ± 23.294 | 1000.788 ± 38.993 |
| str_nw_mera_open_26 | **595.052 ± 5.864** | 892.268 ± 9.044 | 679.122 ± 10.686 | 1745.413 ± 17.851 | 1112.525 ± 36.132 |
| tensornetwork_permutation_focus_step409_316 | **177.189 ± 6.142** | 317.069 ± 5.883 | 454.439 ± 2.949 | 665.054 ± 21.836 | 447.082 ± 116.411 |
| tensornetwork_permutation_light_415 | **184.609 ± 4.854** | 224.478 ± 2.479 | 417.138 ± 3.605 | 692.322 ± 10.709 | 422.547 ± 6.261 |

## Threads: 4

Source report: `data/results/amd-cpu/cpu/einsum/20261223_182139/report.md`.


- Suite: `cpu/einsum`
- Target profile: `amd-cpu`
- Suite file: `benchmarks/cpu/einsum.yaml`
- Run metadata: `data/results/amd-cpu/cpu/einsum/20261223_182139/run.yaml`
- Timestamp: `2026-12-23T18:21:39.199905+00:00`

Latest run: `./scripts/run_all.sh 4`.

This file is generated from one suite run under `data/results/amd-cpu/cpu/einsum/20261223_182139`.

- tenferro-rs commit: `4a9a7fdca885c1717fdf5a7c7c6246920e796dcd`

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
- Python platform: `Linux-7.0.0-1021-aws-x86_64-with-glibc2.39`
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

- `data/results/amd-cpu/cpu/einsum/20261223_182139/jax_cpu_t4_20261223_182139.log`
- `data/results/amd-cpu/cpu/einsum/20261223_182139/julia_omeinsum_t4_20261223_182139.log`
- `data/results/amd-cpu/cpu/einsum/20261223_182139/pytorch_cpu_t4_20261223_182139.log`
- `data/results/amd-cpu/cpu/einsum/20261223_182139/tenferro_eager_t4_20261223_182139.log`
- `data/results/amd-cpu/cpu/einsum/20261223_182139/tenferro_trace_t4_20261223_182139.log`

##### Strategy: opt_flops

Median ± IQR (ms). JULIA_NUM_THREADS=4, OMP_NUM_THREADS=4, RAYON_NUM_THREADS=4.

| Instance | tenferro-rs trace mode (ms) | tenferro-rs eager mode (ms) | PyTorch Python (ms) | JAX Python (XLA CPU dot) (ms) | OMEinsum.jl OpenBLAS (ms) |
|---|---:|---:|---:|---:|---:|
| bin_batched_matmul_b32_m128_n128_k128 | 0.942 ± 0.040 | 0.934 ± 0.046 | **0.779 ± 0.045** | 2.748 ± 0.451 | 11.757 ± 6.602 |
| bin_batched_matmul_b32_m64_n64_k64 | 0.165 ± 0.014 | 0.185 ± 0.010 | **0.122 ± 0.026** | 0.672 ± 0.028 | 0.725 ± 1.349 |
| bin_batched_outer_product_compact_j16_k16_o64_t64 | 0.212 ± 0.026 | 0.209 ± 0.026 | **0.193 ± 0.015** | 0.436 ± 0.032 | 2.492 ± 2.186 |
| bin_batched_outer_product_noncompact_j16_k16_o64_t64 | 0.255 ± 0.025 | 0.207 ± 0.025 | **0.188 ± 0.023** | 0.445 ± 0.032 | 3.800 ± 3.750 |
| bin_elementwise_mul_2048x2048 | 0.614 ± 0.018 | **0.606 ± 0.019** | 4.317 ± 0.234 | 8.457 ± 0.305 | 12.987 ± 0.585 |
| bin_elementwise_mul_512x512 | 0.124 ± 0.003 | **0.111 ± 0.003** | 0.123 ± 0.021 | 0.405 ± 0.108 | 0.240 ± 0.416 |
| bin_matmul_1024 | 13.664 ± 0.052 | 13.466 ± 0.087 | **10.521 ± 0.080** | 28.794 ± 0.831 | 43.015 ± 8.580 |
| bin_matmul_256 | 0.199 ± 0.020 | **0.182 ± 0.014** | 0.221 ± 0.027 | 0.697 ± 0.072 | 0.568 ± 0.134 |
| bin_omeinsum_batched_matmul_8x8_batch_4 | 0.007 ± 0.000 | **0.004 ± 0.000** | 0.022 ± 0.003 | 0.113 ± 0.017 | 0.008 ± 0.001 |
| bin_omeinsum_high_d_12x12_contract_4_batch_4 | 0.024 ± 0.002 | **0.022 ± 0.001** | 0.091 ± 0.003 | 0.172 ± 0.015 | 0.031 ± 0.001 |
| bin_omeinsum_matmul_10x10 | 0.014 ± 0.001 | **0.010 ± 0.000** | 0.018 ± 0.001 | 0.079 ± 0.014 | 0.014 ± 0.001 |
| bin_outer_product_4096 | 16.017 ± 0.410 | 16.642 ± 0.204 | **14.661 ± 0.251** | 22.692 ± 0.240 | 269.672 ± 29.811 |
| bin_permuted_r4_abcd_dbef_acef_d32 | 12.664 ± 0.169 | **11.683 ± 0.049** | 14.375 ± 0.404 | 34.537 ± 3.815 | 38.413 ± 11.975 |
| gm_queen5_5_3.wcsp | 2424.085 ± 26.349 | 2667.465 ± 41.403 | **1813.899 ± 30.783** | 3182.005 ± 66.166 | 6128.854 ± 98.304 |
| lm_batch_likelihood_brackets_4_4d | **9.445 ± 0.095** | 13.320 ± 0.157 | 9.998 ± 0.079 | 21.472 ± 1.095 | 35.192 ± 15.202 |
| lm_batch_likelihood_sentence_3_12d | 14.828 ± 0.080 | 60.940 ± 0.747 | **13.961 ± 0.144** | 48.376 ± 5.566 | 52.873 ± 9.253 |
| lm_batch_likelihood_sentence_4_4d | **10.422 ± 0.094** | 14.453 ± 0.283 | 11.487 ± 0.237 | 23.919 ± 1.366 | 24.625 ± 11.425 |
| nary_matmul_chain_64 | 0.032 ± 0.001 | **0.025 ± 0.000** | 0.036 ± 0.023 | 0.123 ± 0.013 | 0.049 ± 0.006 |
| str_matrix_chain_multiplication_100 | **3.570 ± 0.045** | 3.897 ± 0.049 | 4.327 ± 0.255 | 13.297 ± 0.868 | 13.840 ± 1.145 |
| str_mps_varying_inner_product_200 | **8.536 ± 0.276** | 8.642 ± 0.150 | 8.867 ± 0.295 | 25.895 ± 0.308 | 18.366 ± 2.120 |
| str_nw_mera_closed_120 | **388.756 ± 6.567** | 433.906 ± 9.671 | 539.492 ± 10.952 | 916.293 ± 11.332 | 841.319 ± 46.409 |
| str_nw_mera_open_26 | 358.811 ± 5.385 | 446.786 ± 10.800 | **327.501 ± 9.411** | 767.926 ± 14.019 | 852.942 ± 38.247 |
| tensornetwork_permutation_focus_step409_316 | **119.865 ± 2.183** | 149.692 ± 2.830 | 204.997 ± 1.790 | 353.575 ± 11.041 | 372.756 ± 35.240 |
| tensornetwork_permutation_light_415 | 135.577 ± 1.459 | **102.488 ± 0.560** | 204.005 ± 5.477 | 352.971 ± 12.204 | 383.241 ± 27.102 |

##### Strategy: opt_size

Median ± IQR (ms). JULIA_NUM_THREADS=4, OMP_NUM_THREADS=4, RAYON_NUM_THREADS=4.

| Instance | tenferro-rs trace mode (ms) | tenferro-rs eager mode (ms) | PyTorch Python (ms) | JAX Python (XLA CPU dot) (ms) | OMEinsum.jl OpenBLAS (ms) |
|---|---:|---:|---:|---:|---:|
| bin_batched_matmul_b32_m128_n128_k128 | 0.942 ± 0.040 | 0.934 ± 0.046 | **0.779 ± 0.045** | 2.748 ± 0.451 | 11.757 ± 6.602 |
| bin_batched_matmul_b32_m64_n64_k64 | 0.165 ± 0.014 | 0.185 ± 0.010 | **0.122 ± 0.026** | 0.672 ± 0.028 | 0.725 ± 1.349 |
| bin_batched_outer_product_compact_j16_k16_o64_t64 | 0.212 ± 0.026 | 0.209 ± 0.026 | **0.193 ± 0.015** | 0.436 ± 0.032 | 2.492 ± 2.186 |
| bin_batched_outer_product_noncompact_j16_k16_o64_t64 | 0.255 ± 0.025 | 0.207 ± 0.025 | **0.188 ± 0.023** | 0.445 ± 0.032 | 3.800 ± 3.750 |
| bin_elementwise_mul_2048x2048 | 0.614 ± 0.018 | **0.606 ± 0.019** | 4.317 ± 0.234 | 8.457 ± 0.305 | 12.987 ± 0.585 |
| bin_elementwise_mul_512x512 | 0.124 ± 0.003 | **0.111 ± 0.003** | 0.123 ± 0.021 | 0.405 ± 0.108 | 0.240 ± 0.416 |
| bin_matmul_1024 | 13.664 ± 0.052 | 13.466 ± 0.087 | **10.521 ± 0.080** | 28.794 ± 0.831 | 43.015 ± 8.580 |
| bin_matmul_256 | 0.199 ± 0.020 | **0.182 ± 0.014** | 0.221 ± 0.027 | 0.697 ± 0.072 | 0.568 ± 0.134 |
| bin_omeinsum_batched_matmul_8x8_batch_4 | 0.007 ± 0.000 | **0.004 ± 0.000** | 0.022 ± 0.003 | 0.113 ± 0.017 | 0.008 ± 0.001 |
| bin_omeinsum_high_d_12x12_contract_4_batch_4 | 0.024 ± 0.002 | **0.022 ± 0.001** | 0.091 ± 0.003 | 0.172 ± 0.015 | 0.031 ± 0.001 |
| bin_omeinsum_matmul_10x10 | 0.014 ± 0.001 | **0.010 ± 0.000** | 0.018 ± 0.001 | 0.079 ± 0.014 | 0.014 ± 0.001 |
| bin_outer_product_4096 | 16.017 ± 0.410 | 16.642 ± 0.204 | **14.661 ± 0.251** | 22.692 ± 0.240 | 269.672 ± 29.811 |
| bin_permuted_r4_abcd_dbef_acef_d32 | 12.664 ± 0.169 | **11.683 ± 0.049** | 14.375 ± 0.404 | 34.537 ± 3.815 | 38.413 ± 11.975 |
| gm_queen5_5_3.wcsp | **650.002 ± 8.314** | 773.637 ± 10.827 | 733.969 ± 14.012 | 1272.353 ± 12.718 | 2142.471 ± 75.305 |
| lm_batch_likelihood_brackets_4_4d | 10.599 ± 0.136 | 13.353 ± 0.198 | **10.032 ± 0.159** | 21.575 ± 0.808 | 32.091 ± 6.876 |
| lm_batch_likelihood_sentence_3_12d | 16.689 ± 0.237 | 62.283 ± 0.560 | **14.330 ± 0.189** | 48.118 ± 14.422 | 54.632 ± 20.359 |
| lm_batch_likelihood_sentence_4_4d | **9.529 ± 0.138** | 14.859 ± 0.293 | 10.307 ± 0.235 | 22.072 ± 1.520 | 29.340 ± 11.395 |
| nary_matmul_chain_64 | 0.032 ± 0.001 | **0.025 ± 0.000** | 0.036 ± 0.023 | 0.123 ± 0.013 | 0.049 ± 0.006 |
| str_matrix_chain_multiplication_100 | **3.501 ± 0.033** | 4.339 ± 0.053 | 4.498 ± 0.138 | 12.745 ± 0.729 | 12.663 ± 7.593 |
| str_mps_varying_inner_product_200 | **9.979 ± 0.477** | 10.849 ± 0.270 | 12.663 ± 0.930 | 28.584 ± 0.526 | 15.997 ± 2.064 |
| str_nw_mera_closed_120 | 416.695 ± 5.299 | **397.158 ± 5.731** | 434.543 ± 8.365 | 778.670 ± 15.945 | 645.021 ± 31.740 |
| str_nw_mera_open_26 | 358.717 ± 4.596 | 454.845 ± 4.555 | **338.385 ± 8.940** | 776.476 ± 15.515 | 816.453 ± 12.667 |
| tensornetwork_permutation_focus_step409_316 | **119.865 ± 2.183** | 149.692 ± 2.830 | 204.997 ± 1.790 | 353.575 ± 11.041 | 372.756 ± 35.240 |
| tensornetwork_permutation_light_415 | 135.577 ± 1.459 | **102.488 ± 0.560** | 204.005 ± 5.477 | 352.971 ± 12.204 | 383.241 ± 27.102 |
