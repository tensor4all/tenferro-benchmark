# CPU FFT Benchmark Results

- Suite: `cpu/fft`
- Target profile: `amd-cpu`
- Suite file: `benchmarks/cpu/fft.yaml`
- Run metadata: `data/results/amd-cpu/cpu/fft/20261221_184853/run.yaml`
- Timestamp: `2026-12-21T18:48:53.197747+00:00`

Latest run: `./scripts/run_cpu_fft.sh 1 4`.

This file is generated from sequential CPU FFT runs under `data/results/amd-cpu/cpu/fft/20261221_184853`.

- tenferro-rs commit: `4a9a7fdca885c1717fdf5a7c7c6246920e796dcd`

## CPU Information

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

## Thread Environments

### Threads: 1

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

### Threads: 4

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

## Timing Discipline

- Input tensors are created outside the timed region.
- Each timed call creates the output tensor.
- tenferro-rs immediate rows require BENCH_INCLUDE_SETUP_DIAGNOSTICS=1 and use the separate cpu/fft_setup suite.
- tenferro-rs read rows require BENCH_INCLUDE_SETUP_DIAGNOSTICS=1 because the API performs one-shot planning.
- tenferro-rs cached rows reuse a caller-owned `FftExecutor` across warmups and timed runs.
- tenferro-rs eager rows reuse one `EagerRuntime` and input `EagerTensor`; setup is outside timing.
- tenferro-rs trace rows construct and compile `TracedTensorFftExt` graphs outside timing and reuse the compiled program.
- PyTorch rows use `torch.fft` after warmup, allowing PyTorch internal planning/cache behavior.
- The primary fair comparison is cached `FftExecutor` versus warmed `torch.fft`; one-shot diagnostics are opt-in and never operation comparisons.
- This initial suite only measures 1D transforms to avoid row-major/column-major batched-axis layout artifacts.

## Threads: 1 4

- CSV: `data/results/amd-cpu/cpu/fft/20261221_184853/cpu_fft_t1_20261221_184853.csv`
- CSV: `data/results/amd-cpu/cpu/fft/20261221_184853/cpu_fft_t4_20261221_184853.csv`

## CPU FFT Benchmark Items

Median ± IQR (ms). Missing backends are shown as `-`.

Timing audit: PyTorch 2.12 CPU torch.fft creates and commits a DFTI descriptor per call even after warmup ([upstream source](https://github.com/pytorch/pytorch/blob/7661cd9c6b841b62b7f411aa52ec51f05457263b/aten/src/ATen/native/mkl/SpectralOps.cpp#L490)). Its rows include setup and are noncompliant as operation-only performance evidence; warmed execution does not remove that setup. Input tensors are untimed and allocation-returning calls retain output allocation. Traced calls also include internal session work. No historical timing values have been edited.

### Operation execution

| suite | benchmark | dtype | threads | shape | tenferro-rs one-shot diagnostic (ms) | tenferro-rs TensorRead API (ms) | tenferro-rs cached primary (ms) | tenferro-rs eager mode (ms) | tenferro-rs trace mode (ms) | PyTorch torch.fft (ms) |
|---|---|---:|---:|---|---:|---:|---:|---:|---:|---:|
| cpu/fft | `fft` | c32 | 1 | `1d_n1048576` | skipped | skipped | 4.440 ± 0.060 | 4.566 ± 0.079 | 4.558 ± 0.228 | 8.340 ± 0.358 |
| cpu/fft | `fft` | c32 | 4 | `1d_n1048576` | skipped | skipped | 4.600 ± 0.064 | 4.752 ± 0.121 | 4.565 ± 0.031 | 6.633 ± 0.283 |
| cpu/fft | `fft` | c64 | 1 | `1d_n1048576` | skipped | skipped | 9.594 ± 0.518 | 8.924 ± 0.125 | 9.771 ± 0.435 | 14.556 ± 5.097 |
| cpu/fft | `fft` | c64 | 4 | `1d_n1048576` | skipped | skipped | 9.906 ± 0.218 | 10.349 ± 0.544 | 9.763 ± 0.229 | 14.885 ± 5.923 |
| cpu/fft | `ifft` | c32 | 1 | `1d_n1048576` | skipped | skipped | 4.553 ± 0.224 | 4.329 ± 0.175 | 4.132 ± 0.114 | 8.450 ± 0.449 |
| cpu/fft | `ifft` | c32 | 4 | `1d_n1048576` | skipped | skipped | 4.466 ± 0.105 | 4.611 ± 0.206 | 4.814 ± 0.203 | 2.607 ± 0.101 |
| cpu/fft | `ifft` | c64 | 1 | `1d_n1048576` | skipped | skipped | 8.644 ± 0.220 | 9.246 ± 0.319 | 9.860 ± 0.304 | 14.822 ± 0.827 |
| cpu/fft | `ifft` | c64 | 4 | `1d_n1048576` | skipped | skipped | 9.867 ± 0.637 | 9.661 ± 0.280 | 9.720 ± 0.192 | 14.842 ± 0.477 |
| cpu/fft | `irfft` | c32 | 1 | `1d_n1048576` | skipped | skipped | 2.892 ± 0.039 | 2.974 ± 0.062 | 2.985 ± 0.081 | 13.973 ± 0.281 |
| cpu/fft | `irfft` | c32 | 4 | `1d_n1048576` | skipped | skipped | 2.714 ± 0.030 | 2.736 ± 0.037 | 2.743 ± 0.076 | 3.616 ± 0.165 |
| cpu/fft | `irfft` | c64 | 1 | `1d_n1048576` | skipped | skipped | 5.243 ± 0.062 | 5.284 ± 0.078 | 5.288 ± 0.138 | 14.830 ± 0.319 |
| cpu/fft | `irfft` | c64 | 4 | `1d_n1048576` | skipped | skipped | 5.141 ± 0.129 | 5.121 ± 0.262 | 5.130 ± 0.145 | 13.419 ± 0.303 |
| cpu/fft | `rfft` | f32 | 1 | `1d_n1048576` | skipped | skipped | 2.745 ± 0.023 | 2.754 ± 0.015 | 2.787 ± 0.084 | 13.274 ± 0.398 |
| cpu/fft | `rfft` | f32 | 4 | `1d_n1048576` | skipped | skipped | 2.561 ± 0.031 | 2.563 ± 0.099 | 2.587 ± 0.043 | 3.208 ± 0.188 |
| cpu/fft | `rfft` | f64 | 1 | `1d_n1048576` | skipped | skipped | 4.571 ± 0.169 | 4.557 ± 0.156 | 4.653 ± 0.055 | 15.345 ± 0.218 |
| cpu/fft | `rfft` | f64 | 4 | `1d_n1048576` | skipped | skipped | 4.450 ± 0.227 | 4.638 ± 0.403 | 4.895 ± 0.091 | 14.388 ± 0.269 |

Notes:

- pytorch-cpu: torch.fft warmup before measured runs; input allocation outside timed region; operations_per_sample=1; median_batch_ms=13.273974
- pytorch-cpu: torch.fft warmup before measured runs; input allocation outside timed region; operations_per_sample=1; median_batch_ms=13.418509
- pytorch-cpu: torch.fft warmup before measured runs; input allocation outside timed region; operations_per_sample=1; median_batch_ms=13.972601
- pytorch-cpu: torch.fft warmup before measured runs; input allocation outside timed region; operations_per_sample=1; median_batch_ms=14.387980
- pytorch-cpu: torch.fft warmup before measured runs; input allocation outside timed region; operations_per_sample=1; median_batch_ms=14.556274
- pytorch-cpu: torch.fft warmup before measured runs; input allocation outside timed region; operations_per_sample=1; median_batch_ms=14.821740
- pytorch-cpu: torch.fft warmup before measured runs; input allocation outside timed region; operations_per_sample=1; median_batch_ms=14.829501
- pytorch-cpu: torch.fft warmup before measured runs; input allocation outside timed region; operations_per_sample=1; median_batch_ms=14.842492
- pytorch-cpu: torch.fft warmup before measured runs; input allocation outside timed region; operations_per_sample=1; median_batch_ms=14.885326
- pytorch-cpu: torch.fft warmup before measured runs; input allocation outside timed region; operations_per_sample=1; median_batch_ms=15.344966
- pytorch-cpu: torch.fft warmup before measured runs; input allocation outside timed region; operations_per_sample=1; median_batch_ms=2.607455
- pytorch-cpu: torch.fft warmup before measured runs; input allocation outside timed region; operations_per_sample=1; median_batch_ms=3.208433
- pytorch-cpu: torch.fft warmup before measured runs; input allocation outside timed region; operations_per_sample=1; median_batch_ms=3.615949
- pytorch-cpu: torch.fft warmup before measured runs; input allocation outside timed region; operations_per_sample=1; median_batch_ms=6.632716
- pytorch-cpu: torch.fft warmup before measured runs; input allocation outside timed region; operations_per_sample=1; median_batch_ms=8.339643
- pytorch-cpu: torch.fft warmup before measured runs; input allocation outside timed region; operations_per_sample=1; median_batch_ms=8.449968
- tenferro-fft-eager: EagerFftOps with one reused eager session and prepared input; operations_per_sample=1; median_batch_ms=10.349323
- tenferro-fft-eager: EagerFftOps with one reused eager session and prepared input; operations_per_sample=1; median_batch_ms=2.563275
- tenferro-fft-eager: EagerFftOps with one reused eager session and prepared input; operations_per_sample=1; median_batch_ms=2.736363
- tenferro-fft-eager: EagerFftOps with one reused eager session and prepared input; operations_per_sample=1; median_batch_ms=2.754293
- tenferro-fft-eager: EagerFftOps with one reused eager session and prepared input; operations_per_sample=1; median_batch_ms=2.974121
- tenferro-fft-eager: EagerFftOps with one reused eager session and prepared input; operations_per_sample=1; median_batch_ms=4.329380
- tenferro-fft-eager: EagerFftOps with one reused eager session and prepared input; operations_per_sample=1; median_batch_ms=4.556989
- tenferro-fft-eager: EagerFftOps with one reused eager session and prepared input; operations_per_sample=1; median_batch_ms=4.566042
- tenferro-fft-eager: EagerFftOps with one reused eager session and prepared input; operations_per_sample=1; median_batch_ms=4.611162
- tenferro-fft-eager: EagerFftOps with one reused eager session and prepared input; operations_per_sample=1; median_batch_ms=4.637782
- tenferro-fft-eager: EagerFftOps with one reused eager session and prepared input; operations_per_sample=1; median_batch_ms=4.752303
- tenferro-fft-eager: EagerFftOps with one reused eager session and prepared input; operations_per_sample=1; median_batch_ms=5.120821
- tenferro-fft-eager: EagerFftOps with one reused eager session and prepared input; operations_per_sample=1; median_batch_ms=5.284252
- tenferro-fft-eager: EagerFftOps with one reused eager session and prepared input; operations_per_sample=1; median_batch_ms=8.924365
- tenferro-fft-eager: EagerFftOps with one reused eager session and prepared input; operations_per_sample=1; median_batch_ms=9.245774
- tenferro-fft-eager: EagerFftOps with one reused eager session and prepared input; operations_per_sample=1; median_batch_ms=9.661309
- tenferro-fft-executor-cached: FftExecutor reused across warmups and measured runs; operations_per_sample=1; median_batch_ms=2.561231
- tenferro-fft-executor-cached: FftExecutor reused across warmups and measured runs; operations_per_sample=1; median_batch_ms=2.713929
- tenferro-fft-executor-cached: FftExecutor reused across warmups and measured runs; operations_per_sample=1; median_batch_ms=2.744980
- tenferro-fft-executor-cached: FftExecutor reused across warmups and measured runs; operations_per_sample=1; median_batch_ms=2.892169
- tenferro-fft-executor-cached: FftExecutor reused across warmups and measured runs; operations_per_sample=1; median_batch_ms=4.439734
- tenferro-fft-executor-cached: FftExecutor reused across warmups and measured runs; operations_per_sample=1; median_batch_ms=4.450113
- tenferro-fft-executor-cached: FftExecutor reused across warmups and measured runs; operations_per_sample=1; median_batch_ms=4.466457
- tenferro-fft-executor-cached: FftExecutor reused across warmups and measured runs; operations_per_sample=1; median_batch_ms=4.553333
- tenferro-fft-executor-cached: FftExecutor reused across warmups and measured runs; operations_per_sample=1; median_batch_ms=4.571480
- tenferro-fft-executor-cached: FftExecutor reused across warmups and measured runs; operations_per_sample=1; median_batch_ms=4.599935
- tenferro-fft-executor-cached: FftExecutor reused across warmups and measured runs; operations_per_sample=1; median_batch_ms=5.140540
- tenferro-fft-executor-cached: FftExecutor reused across warmups and measured runs; operations_per_sample=1; median_batch_ms=5.242620
- tenferro-fft-executor-cached: FftExecutor reused across warmups and measured runs; operations_per_sample=1; median_batch_ms=8.644157
- tenferro-fft-executor-cached: FftExecutor reused across warmups and measured runs; operations_per_sample=1; median_batch_ms=9.593551
- tenferro-fft-executor-cached: FftExecutor reused across warmups and measured runs; operations_per_sample=1; median_batch_ms=9.866844
- tenferro-fft-executor-cached: FftExecutor reused across warmups and measured runs; operations_per_sample=1; median_batch_ms=9.905863
- tenferro-fft-immediate: API includes per-call planning; use shared cached executor for short operation timing
- tenferro-fft-read: API includes per-call planning; use shared cached executor for short operation timing
- tenferro-fft-trace: TracedTensorFftExt graph compiled once; compiled program reused across runs; operations_per_sample=1; median_batch_ms=2.586830
- tenferro-fft-trace: TracedTensorFftExt graph compiled once; compiled program reused across runs; operations_per_sample=1; median_batch_ms=2.743163
- tenferro-fft-trace: TracedTensorFftExt graph compiled once; compiled program reused across runs; operations_per_sample=1; median_batch_ms=2.787242
- tenferro-fft-trace: TracedTensorFftExt graph compiled once; compiled program reused across runs; operations_per_sample=1; median_batch_ms=2.984907
- tenferro-fft-trace: TracedTensorFftExt graph compiled once; compiled program reused across runs; operations_per_sample=1; median_batch_ms=4.132456
- tenferro-fft-trace: TracedTensorFftExt graph compiled once; compiled program reused across runs; operations_per_sample=1; median_batch_ms=4.558090
- tenferro-fft-trace: TracedTensorFftExt graph compiled once; compiled program reused across runs; operations_per_sample=1; median_batch_ms=4.564683
- tenferro-fft-trace: TracedTensorFftExt graph compiled once; compiled program reused across runs; operations_per_sample=1; median_batch_ms=4.653192
- tenferro-fft-trace: TracedTensorFftExt graph compiled once; compiled program reused across runs; operations_per_sample=1; median_batch_ms=4.813634
- tenferro-fft-trace: TracedTensorFftExt graph compiled once; compiled program reused across runs; operations_per_sample=1; median_batch_ms=4.895475
- tenferro-fft-trace: TracedTensorFftExt graph compiled once; compiled program reused across runs; operations_per_sample=1; median_batch_ms=5.130115
- tenferro-fft-trace: TracedTensorFftExt graph compiled once; compiled program reused across runs; operations_per_sample=1; median_batch_ms=5.287807
- tenferro-fft-trace: TracedTensorFftExt graph compiled once; compiled program reused across runs; operations_per_sample=1; median_batch_ms=9.720367
- tenferro-fft-trace: TracedTensorFftExt graph compiled once; compiled program reused across runs; operations_per_sample=1; median_batch_ms=9.763050
- tenferro-fft-trace: TracedTensorFftExt graph compiled once; compiled program reused across runs; operations_per_sample=1; median_batch_ms=9.771347
- tenferro-fft-trace: TracedTensorFftExt graph compiled once; compiled program reused across runs; operations_per_sample=1; median_batch_ms=9.859558
