# GPU Benchmark Results

- Target profile: `nvidia-gpu`
- Suite: `gpu/dense`
- Suite file: `/tmp/actions-runner/_work/tenferro-benchmark/tenferro-benchmark/data/results/nvidia-gpu/gpu/routine_selection/20261227_013009/gpu_dense.yaml`
- Timestamp: `2026-12-27T01:30:09+00:00`
- tenferro-rs commit: `4a9a7fdca885c1717fdf5a7c7c6246920e796dcd`
- Effort: `standard`; manifest version: `2`
- Selection and case accounting: `/tmp/actions-runner/_work/tenferro-benchmark/tenferro-benchmark/data/results/nvidia-gpu/gpu/routine_selection/20261227_013009/selection.json` (see adjacent `case_status.json` and `report.md`; unselected rows are not covered)

## GPU Information

- Device: `cuda:0`
- Name: `NVIDIA A100 80GB PCIe`
- UUID: `GPU-ffe68940-7635-62ad-804a-c6d9eb6979b9`
- Memory: `80 GiB`
- Driver version: `595.112.13`
- CUDA version: `13.2`
- CUDA runtime: `12.8`
- cuDNN version: `91900`
- Container: `devcontainer`
- CUDA toolkit: `unknown`
- CUDA toolkit root: `/opt/tenferro-benchmark-ci/cuda`
- cuTENSOR version: `2.2.0`
- cuSOLVER version: `11.7.3`

## CPU Information

- Model: `AMD EPYC 7543 32-Core Processor`
- Vendor: `AuthenticAMD`
- Logical CPUs: `128`
- Sockets: `2`
- Cores per socket: `32`
- Threads per core: `2`
- NUMA nodes: `2`
- Transparent huge pages: `madvise (always [madvise] never)`
- Transparent huge page defrag: `madvise (always defer defer+madvise [madvise] never)`
- Python platform: `Linux-6.8.0-149-generic-x86_64-with-glibc2.39`
- L3 domains (shared CPUs): `0-3,64-67; 4-7,68-71; 8-11,72-75; 12-15,76-79; 16-19,80-83; 20-23,84-87; 24-27,88-91; 28-31,92-95; 32-35,96-99; 36-39,100-103; 40-43,104-107; 44-47,108-111; 48-51,112-115; 52-55,116-119; 56-59,120-123; 60-63,124-127`
- CPU boost: `enabled`
- Container: `devcontainer`

Median time is reported in milliseconds for `ok` records.
Inputs are prepared on the GPU before timed runs; initial host-to-device transfer is outside the timed region.
Timed runs include the host API call and backend-native device synchronization. tenferro-rs CUDA uses the explicit tenferro-rs synchronize API without downloading result tensors in the timed region.
Dense and einsum inputs use the same deterministic benchmark generator in the Rust and Python runners; host-to-device layout conversion remains outside the timed region.
tenferro-rs uses native column-major GPU tensors; PyTorch and vendor-wrapper columns use their native row-major framework tensors unless noted.
The cuSOLVER column is torch.linalg with preferred_linalg_library=cusolver; for SVD it pins driver=gesvd as a QR-based cuSOLVER comparison. tenferro-rs CUDA SVD uses its backend default driver policy, currently gesvdj for matrices with both dimensions at most 1024 and gesvd otherwise.
Non-`ok` cells show the structured backend status.

## gpu/dense / batched_matmul / allocating output / latency

| Problem | tenferro-rs CUDA trace | PyTorch CUDA | JAX CUDA JIT |
|---|---:|---:|---:|
| dense_batched_matmul_f64_b16_32 | 0.025 | 0.008 | 0.046 |

## gpu/dense / batched_matmul / allocating output / throughput

| Problem | tenferro-rs CUDA trace | PyTorch CUDA | JAX CUDA JIT |
|---|---:|---:|---:|
| dense_batched_matmul_f64_b1024_256 | 2.367 | 2.089 | 2.096 |

## gpu/dense / eigh / allocating output / throughput

| Problem | tenferro-rs CUDA trace | PyTorch CUDA | JAX CUDA JIT |
|---|---:|---:|---:|
| dense_eigh_f64_1024 | 14.349 | 13.943 | 14.548 |

## gpu/dense / matmul / allocating output / throughput

| Problem | tenferro-rs CUDA trace | PyTorch CUDA | JAX CUDA JIT |
|---|---:|---:|---:|
| dense_matmul_f64_3072 | 3.172 | 3.131 | 3.273 |

## gpu/dense / qr / allocating output / throughput

| Problem | tenferro-rs CUDA trace | PyTorch CUDA | JAX CUDA JIT |
|---|---:|---:|---:|
| dense_qr_f64_1536 | 11.797 | 11.779 | 11.960 |

## gpu/dense / solve / allocating output / throughput

| Problem | tenferro-rs CUDA trace | PyTorch CUDA | JAX CUDA JIT |
|---|---:|---:|---:|
| dense_solve_f64_2048_rhs16 | 10.280 | 10.219 | 10.624 |

## gpu/dense / svd / allocating output / throughput

> **SVD note:** SVD rows use synchronized timed regions and matched Rust/Python input generators. tenferro-rs CUDA uses its backend default driver policy, currently gesvdj for matrices with both dimensions at most 1024 and gesvd otherwise. The cuSOLVER column pins torch.linalg.svd driver=gesvd as a QR-based cuSOLVER comparison; PyTorch's default row may use a different SVD driver and row-major framework layout.

| Problem | tenferro-rs CUDA trace | PyTorch CUDA | JAX CUDA JIT |
|---|---:|---:|---:|
| dense_svd_f64_256 | 11.994 | 12.231 | 11.992 |

## API-inclusive eager results

These values include eager dispatch through the `EagerTensor` API and any AD bookkeeping or output wrapping performed by the call.

### gpu/dense / batched_matmul / allocating output / latency

| Problem | tenferro-rs CUDA eager |
|---|---:|
| dense_batched_matmul_f64_b16_32 | 0.012 |

### gpu/dense / batched_matmul / allocating output / throughput

| Problem | tenferro-rs CUDA eager |
|---|---:|
| dense_batched_matmul_f64_b1024_256 | 2.366 |

### gpu/dense / eigh / allocating output / throughput

| Problem | tenferro-rs CUDA eager |
|---|---:|
| dense_eigh_f64_1024 | 14.001 |

### gpu/dense / matmul / allocating output / throughput

| Problem | tenferro-rs CUDA eager |
|---|---:|
| dense_matmul_f64_3072 | 3.158 |

### gpu/dense / qr / allocating output / throughput

| Problem | tenferro-rs CUDA eager |
|---|---:|
| dense_qr_f64_1536 | 11.870 |

### gpu/dense / solve / allocating output / throughput

| Problem | tenferro-rs CUDA eager |
|---|---:|
| dense_solve_f64_2048_rhs16 | 10.272 |

### gpu/dense / svd / allocating output / throughput

| Problem | tenferro-rs CUDA eager |
|---|---:|
| dense_svd_f64_256 | 11.937 |

## Sampling

JAX uses compiled JIT execution; compilation, planning and numerical checks are outside timing. PyTorch uses eager execution. Samples retain every output until native synchronization and clock stop. Values are normalized per declared operation.

| Problem | Backend | Ops/sample | Raw batch ms | Setup and precision |
| --- | --- | ---: | --- | --- |
| dense_matmul_f64_3072 | tenferro-cuda-trace | 1 | 3.16886, 3.1667, 3.17331, 3.17044, 3.18012, 3.17211, 3.17324 | one caller-held CUDA engine for every sample; each Runtime::run call pays its own device-completion barrier inside the batch interval; inputs, plans and compilation outside clocks; native declared dtype; no AD recording |
| dense_batched_matmul_f64_b1024_256 | tenferro-cuda-trace | 1 | 2.36852, 2.36715, 2.3667, 2.36537, 2.36616, 2.36872, 2.36766 | one caller-held CUDA engine for every sample; each Runtime::run call pays its own device-completion barrier inside the batch interval; inputs, plans and compilation outside clocks; native declared dtype; no AD recording |
| dense_qr_f64_1536 | tenferro-cuda-trace | 1 | 11.7889, 11.8033, 11.7974, 11.796, 11.7979 | one caller-held CUDA engine for every sample; each Runtime::run call pays its own device-completion barrier inside the batch interval; inputs, plans and compilation outside clocks; native declared dtype; no AD recording |
| dense_solve_f64_2048_rhs16 | tenferro-cuda-trace | 1 | 10.2787, 10.2911, 10.2885, 10.2778, 10.2803 | one caller-held CUDA engine for every sample; each Runtime::run call pays its own device-completion barrier inside the batch interval; inputs, plans and compilation outside clocks; native declared dtype; no AD recording |
| dense_svd_f64_256 | tenferro-cuda-trace | 1 | 11.9944, 11.9934, 11.9722, 12.0043, 11.9995 | one caller-held CUDA engine for every sample; each Runtime::run call pays its own device-completion barrier inside the batch interval; inputs, plans and compilation outside clocks; native declared dtype; no AD recording |
| dense_eigh_f64_1024 | tenferro-cuda-trace | 1 | 14.3827, 14.325, 14.3485, 14.4194, 14.3084 | one caller-held CUDA engine for every sample; each Runtime::run call pays its own device-completion barrier inside the batch interval; inputs, plans and compilation outside clocks; native declared dtype; no AD recording |
| dense_batched_matmul_f64_b16_32 | tenferro-cuda-trace | 128 | 3.13213, 3.11985, 3.14077, 3.15758, 3.1136, 3.94871, 3.19901 | one caller-held CUDA engine for every sample; each Runtime::run call pays its own device-completion barrier inside the batch interval; inputs, plans and compilation outside clocks; native declared dtype; no AD recording |
| dense_matmul_f64_3072 | tenferro-cuda-eager | 1 | 3.15975, 3.15918, 3.16033, 3.15819, 3.15716, 3.15776, 3.15707 | one entered eager session; input wrapping, transfers, argument handles, initialization and validation outside clocks; native declared dtype; no AD recording |
| dense_batched_matmul_f64_b1024_256 | tenferro-cuda-eager | 1 | 2.36863, 2.36855, 2.37126, 2.36283, 2.36235, 2.36196, 2.36571 | one entered eager session; input wrapping, transfers, argument handles, initialization and validation outside clocks; native declared dtype; no AD recording |
| dense_qr_f64_1536 | tenferro-cuda-eager | 1 | 11.8704, 11.8613, 11.8763, 11.8784, 11.8698 | one entered eager session; input wrapping, transfers, argument handles, initialization and validation outside clocks; native declared dtype; no AD recording |
| dense_solve_f64_2048_rhs16 | tenferro-cuda-eager | 1 | 10.279, 10.2775, 10.2722, 10.2665, 10.2606 | one entered eager session; input wrapping, transfers, argument handles, initialization and validation outside clocks; native declared dtype; no AD recording |
| dense_svd_f64_256 | tenferro-cuda-eager | 1 | 11.9411, 11.9298, 11.9448, 11.9366, 11.9272 | one entered eager session; input wrapping, transfers, argument handles, initialization and validation outside clocks; native declared dtype; no AD recording |
| dense_eigh_f64_1024 | tenferro-cuda-eager | 1 | 14.0245, 13.9363, 14.0291, 14.001, 13.9501 | one entered eager session; input wrapping, transfers, argument handles, initialization and validation outside clocks; native declared dtype; no AD recording |
| dense_batched_matmul_f64_b16_32 | tenferro-cuda-eager | 128 | 1.5607, 1.55099, 1.54314, 1.55495, 1.54452, 1.55984, 1.55659 | one entered eager session; input wrapping, transfers, argument handles, initialization and validation outside clocks; native declared dtype; no AD recording |
| dense_matmul_f64_3072 | pytorch-cuda | 1 | 3.13142, 3.13238, 3.13687, 3.13058, 3.13139, 3.12798, 3.12767 | inputs/transfers, plans, compilation, lazy initialization and validation outside clocks; JAX x64/highest; PyTorch TF32 disabled |
| dense_batched_matmul_f64_b1024_256 | pytorch-cuda | 1 | 2.09607, 2.08812, 2.08856, 2.09981, 2.09482, 2.08757, 2.08554 | inputs/transfers, plans, compilation, lazy initialization and validation outside clocks; JAX x64/highest; PyTorch TF32 disabled |
| dense_qr_f64_1536 | pytorch-cuda | 1 | 11.7787, 11.7767, 11.7763, 11.7808, 11.7787 | inputs/transfers, plans, compilation, lazy initialization and validation outside clocks; JAX x64/highest; PyTorch TF32 disabled |
| dense_solve_f64_2048_rhs16 | pytorch-cuda | 1 | 10.2291, 10.2189, 10.2076, 10.2121, 10.2348 | inputs/transfers, plans, compilation, lazy initialization and validation outside clocks; JAX x64/highest; PyTorch TF32 disabled |
| dense_svd_f64_256 | pytorch-cuda | 1 | 12.2375, 12.2271, 12.2296, 12.231, 12.2331 | inputs/transfers, plans, compilation, lazy initialization and validation outside clocks; JAX x64/highest; PyTorch TF32 disabled |
| dense_eigh_f64_1024 | pytorch-cuda | 1 | 13.9333, 13.9432, 13.943, 14.0344, 13.9607 | inputs/transfers, plans, compilation, lazy initialization and validation outside clocks; JAX x64/highest; PyTorch TF32 disabled |
| dense_batched_matmul_f64_b16_32 | pytorch-cuda | 256 | 2.16883, 2.1734, 2.16786, 2.15844, 2.19987, 2.17357, 2.1702 | inputs/transfers, plans, compilation, lazy initialization and validation outside clocks; JAX x64/highest; PyTorch TF32 disabled |
| dense_matmul_f64_3072 | jax-cuda | 1 | 3.22665, 3.24404, 3.24774, 3.27338, 3.28019, 3.27403, 3.27407 | inputs/transfers, plans, compilation, lazy initialization and validation outside clocks; JAX x64/highest; PyTorch TF32 disabled |
| dense_batched_matmul_f64_b1024_256 | jax-cuda | 1 | 2.09551, 2.08541, 2.08232, 2.09859, 2.08084, 2.10839, 2.12363 | inputs/transfers, plans, compilation, lazy initialization and validation outside clocks; JAX x64/highest; PyTorch TF32 disabled |
| dense_qr_f64_1536 | jax-cuda | 1 | 11.9403, 11.9485, 11.9597, 11.9775, 11.9962 | inputs/transfers, plans, compilation, lazy initialization and validation outside clocks; JAX x64/highest; PyTorch TF32 disabled |
| dense_solve_f64_2048_rhs16 | jax-cuda | 1 | 10.6104, 10.6238, 10.6175, 10.6616, 10.8915 | inputs/transfers, plans, compilation, lazy initialization and validation outside clocks; JAX x64/highest; PyTorch TF32 disabled |
| dense_svd_f64_256 | jax-cuda | 1 | 11.9919, 11.9942, 11.987, 12.0099, 11.9885 | inputs/transfers, plans, compilation, lazy initialization and validation outside clocks; JAX x64/highest; PyTorch TF32 disabled |
| dense_eigh_f64_1024 | jax-cuda | 1 | 14.5698, 14.5477, 14.6966, 14.4983, 14.5044 | inputs/transfers, plans, compilation, lazy initialization and validation outside clocks; JAX x64/highest; PyTorch TF32 disabled |
| dense_batched_matmul_f64_b16_32 | jax-cuda | 64 | 2.88164, 2.9665, 2.88179, 2.87147, 3.32715, 3.32514, 3.06658 | inputs/transfers, plans, compilation, lazy initialization and validation outside clocks; JAX x64/highest; PyTorch TF32 disabled |

## Output retention bounds

These intrinsic single outputs exceed the configured batch budget. Samples contain one operation; the effective bound is raised explicitly to that one output, without shrinking the workload.

| Problem | Backend | Bytes/output | Configured budget | Effective bound | Ops/sample |
|---|---|---:|---:|---:|---:|
| dense_batched_matmul_f64_b1024_256 | tenferro-cuda-trace | 536870912 | 268435456 | 536870912 | 1 |
| dense_batched_matmul_f64_b1024_256 | tenferro-cuda-eager | 536870912 | 268435456 | 536870912 | 1 |
| dense_batched_matmul_f64_b1024_256 | pytorch-cuda | 536870912 | 268435456 | 536870912 | 1 |
| dense_batched_matmul_f64_b1024_256 | jax-cuda | 536870912 | 268435456 | 536870912 | 1 |
