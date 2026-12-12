# GPU Benchmark Results

- Target profile: `nvidia-gpu`
- Suite: `gpu/tensornetwork`
- Suite file: `/tmp/actions-runner/_work/tenferro-benchmark/tenferro-benchmark/data/results/nvidia-gpu/gpu/routine_selection/20261212_082447/gpu_tensornetwork.yaml`
- Timestamp: `2026-12-12T08:24:47+00:00`
- tenferro-rs commit: `d87a554ba64117525dd5c2415b373f8ebd09891c`
- Effort: `standard`; manifest version: `2`
- Selection and case accounting: `/tmp/actions-runner/_work/tenferro-benchmark/tenferro-benchmark/data/results/nvidia-gpu/gpu/routine_selection/20261212_082447/selection.json` (see adjacent `case_status.json` and `report.md`; unselected rows are not covered)

## GPU Information

- Device: `cuda:0`
- Name: `NVIDIA A100 80GB PCIe`
- UUID: `GPU-6cfa2eb8-9f83-18aa-19dd-6183af19eaf7`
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

- Model: `AMD EPYC 9454 48-Core Processor`
- Vendor: `AuthenticAMD`
- Logical CPUs: `192`
- Sockets: `2`
- Cores per socket: `48`
- Threads per core: `2`
- NUMA nodes: `2`
- Transparent huge pages: `madvise (always [madvise] never)`
- Transparent huge page defrag: `madvise (always defer defer+madvise [madvise] never)`
- Python platform: `Linux-6.8.0-149-generic-x86_64-with-glibc2.39`
- L3 domains (shared CPUs): `0-5,96-101; 6-11,102-107; 12-17,108-113; 18-23,114-119; 24-29,120-125; 30-35,126-131; 36-41,132-137; 42-47,138-143; 48-53,144-149; 54-59,150-155; 60-65,156-161; 66-71,162-167; 72-77,168-173; 78-83,174-179; 84-89,180-185; 90-95,186-191`
- CPU boost: `enabled`
- Container: `devcontainer`

Median time is reported in milliseconds for `ok` records.
Inputs are prepared on the GPU before timed runs; initial host-to-device transfer is outside the timed region.
Timed runs include the host API call and backend-native device synchronization. tenferro-rs CUDA uses the explicit tenferro-rs synchronize API without downloading result tensors in the timed region.
Dense and einsum inputs use the same deterministic benchmark generator in the Rust and Python runners; host-to-device layout conversion remains outside the timed region.
tenferro-rs uses native column-major GPU tensors; PyTorch and vendor-wrapper columns use their native row-major framework tensors unless noted.
The cuSOLVER column is torch.linalg with preferred_linalg_library=cusolver; for SVD it pins driver=gesvd as a QR-based cuSOLVER comparison. tenferro-rs CUDA SVD uses its backend default driver policy, currently gesvdj for matrices with both dimensions at most 1024 and gesvd otherwise.
Non-`ok` cells show the structured backend status.

## gpu/tensornetwork / tensor_network_contract / allocating output

| Problem | tenferro-rs CUDA trace | PyTorch CUDA | JAX CUDA tree JIT |
|---|---:|---:|---:|
| tensornetwork_permutation_optimized_f32 | 53.041 | 101.295 | 129.910 |

## API-inclusive eager results

These values include eager dispatch through the `EagerTensor` API and any AD bookkeeping or output wrapping performed by the call.

### gpu/tensornetwork / tensor_network_contract / allocating output

| Problem | tenferro-rs CUDA eager |
|---|---:|
| tensornetwork_permutation_optimized_f32 | 51.179 |

## Sampling

JAX uses compiled JIT execution; compilation, planning and numerical checks are outside timing. PyTorch uses eager execution. Samples retain every output until native synchronization and clock stop. Values are normalized per declared operation.

| Problem | Backend | Ops/sample | Raw batch ms | Setup and precision |
| --- | --- | ---: | --- | --- |
| tensornetwork_permutation_optimized_f32 | tenferro-cuda-trace | 1 | 53.0505, 52.9574, 53.0239, 53.0323, 59.3658, 63.919, 53.2703, 52.9867, 52.998, 53.0658 | one caller-held CUDA engine for every sample; each Runtime::run call pays its own device-completion barrier inside the batch interval; inputs, plans and compilation outside clocks; native declared dtype; no AD recording |
| tensornetwork_permutation_optimized_f32 | tenferro-cuda-eager | 1 | 51.1488, 51.4216, 51.1741, 57.3504, 58.186, 51.115, 51.1457, 51.1843, 51.0971, 51.3088 | one entered eager session; input wrapping, transfers, argument handles, initialization and validation outside clocks; native declared dtype; no AD recording |
| tensornetwork_permutation_optimized_f32 | pytorch-cuda | 1 | 101.869, 101.301, 101.277, 101.598, 101.26, 101.306, 101.249, 101.256, 101.289, 107.669 | inputs/transfers, plans, compilation, lazy initialization and validation outside clocks; JAX x64/highest; PyTorch TF32 disabled |
| tensornetwork_permutation_optimized_f32 | jax-cuda-tree-jit | 1 | 130.131, 130.188, 130.336, 130.569, 129.742, 129.252, 129.688, 129.877, 129.942, 129.515 | inputs/transfers, plans, compilation, lazy initialization and validation outside clocks; JAX x64/highest; PyTorch TF32 disabled |
