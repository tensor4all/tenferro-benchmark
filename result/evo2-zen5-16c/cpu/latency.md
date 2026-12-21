# CPU latency: eager per-op overhead, f32 [2,2] exp vs LibTorch C++

- Suite: `cpu/latency`
- Host: `EVO-X2` — AMD RYZEN AI MAX+ 395 w/ Radeon 8060S
- Threads: [1, 8] (`at::set_num_threads`, tenferro thread budget recorded per run)
- Governor: `performance`; boost: **disabled** (recorded, not changed)
- tenferro-rs: `4a9a7fdca885c1717fdf5a7c7c6246920e796dcd`
- LibTorch: `2.7.0+cpu` (build: `cpu`)
- Raw run: `data/results/evo2-zen5-16c/cpu/latency/825`

Fixed case from `tenferro-rs#2775/#3082`. Each sample is a chain of N forward `exp` calls on f32 `[2,2]`. The combined tracked arm times the chain, scalar sum and backward in one interval; historical tracked-forward rows measure forward only. Per-op µs is the slope between N = 10 and N = 100. Inputs, engines, thread pools and eager runtimes stay outside the timer, as does graph construction for the backward-only diagnostic. Backends alternate inside the job for 3 rounds. Ratios are same-host only. N-exp f32 values overflow; validation checks one exp (and the one-op grad) on the fixed input.

The LibTorch inference-mode op call includes ATen dispatch and allocation; its ratio is end-to-end.

| arm | threads | tenferro µs/op | LibTorch C++ µs/op | tenferro / LibTorch | rounds |
|---|---:|---:|---:|---:|---:|
| `forward_direct_vs_inference` | 1 | 0.481 | 0.614 | 0.783× | 3 |
| `forward_direct_vs_inference` | 8 | 0.483 | 0.614 | 0.788× | 3 |
| `forward_eager_untracked` | 1 | 0.685 | 0.690 | 0.993× | 3 |
| `forward_eager_untracked` | 8 | 0.671 | 0.686 | 0.978× | 3 |
| `forward_backward_eager_tracked` | 1 | 3.267 | 4.380 | 0.746× | 3 |
| `forward_backward_eager_tracked` | 8 | 3.393 | 4.415 | 0.769× | 3 |

Backward breakdown (not an arm), 1T: tenferro 2.385 µs/op, LibTorch C++ 2.897 µs/op, tenferro / LibTorch 0.823×. This backward-only slope is diagnostic and is not added to any arm.

Backward breakdown (not an arm), 8T: tenferro 2.481 µs/op, LibTorch C++ 2.909 µs/op, tenferro / LibTorch 0.853×. This backward-only slope is diagnostic and is not added to any arm.

## Report-only ratio gates

The `tenferro-rs#2775` goal is `tenferro / LibTorch <= 1.0`. These rows are report-only and never fail the run.

| case | max ratio | measured ratio | status |
|---|---:|---:|---|
| `forward_backward_eager_tracked_t1` | 1.00× | 0.75× | `met` |
| `forward_backward_eager_tracked_t8` | 1.00× | 0.77× | `met` |
| `forward_direct_vs_inference_t1` | 1.00× | 0.78× | `met` |
| `forward_direct_vs_inference_t8` | 1.00× | 0.79× | `met` |
| `forward_eager_untracked_t1` | 1.00× | 0.99× | `met` |
| `forward_eager_untracked_t8` | 1.00× | 0.98× | `met` |

## Observed CPU MHz after subprocess

`/proc/cpuinfo` `cpu MHz` read after each subprocess for all allocated CPUs (recorded, not during timing).

| threads | records | measured CPUs | measured min / median / max MHz | observer min / median / max MHz |
|---:|---:|---|---|---|
| 1 | 48 | `[0]` | 2972.6 / 2977.6 / 2981.3 | 2000.0 / 2000.0 / 2999.3 |
| 8 | 48 | `[0, 1, 2, 3, 4, 5, 6, 7]` | 2000.0 / 2466.9 / 2982.6 | 2000.0 / 2000.0 / 2995.2 |

Offline active-only check: threshold **2,850,000 kHz**. Exact 2,000,000 kHz (`scaling_min_freq`) readings in the raw thread and backend rows are treated as idle inspection samples, not failures. The count can vary per subprocess. This is a post-exit inference, not an in-timer clock measurement.

| threads | active readings | excluded idle readings | active min / median / max MHz | status |
|---:|---:|---:|---|---|
| 1 | 48 | 0 | 2972.6 / 2977.6 / 2981.3 | pass |
| 8 | 192 | 192 | 2933.7 / 2960.6 / 2982.6 | pass |

## Per-N medians (ns per chain)

| arm | threads | backend | N=10 | N=100 |
|---|---:|---|---:|---:|
| `forward_direct_vs_inference` | 1 | `tenferro-rs` | 4875.3 | 48152.3 |
| `forward_direct_vs_inference` | 1 | `libtorch-cpp` | 6446.6 | 61691.2 |
| `forward_direct_vs_inference` | 8 | `tenferro-rs` | 4818.2 | 48379.6 |
| `forward_direct_vs_inference` | 8 | `libtorch-cpp` | 6392.5 | 61608.5 |
| `forward_eager_untracked` | 1 | `tenferro-rs` | 6831.5 | 68489.5 |
| `forward_eager_untracked` | 1 | `libtorch-cpp` | 7346.9 | 69444.5 |
| `forward_eager_untracked` | 8 | `tenferro-rs` | 6718.6 | 67124.3 |
| `forward_eager_untracked` | 8 | `libtorch-cpp` | 7344.5 | 69107.8 |
| `forward_backward_eager_tracked` | 1 | `tenferro-rs` | 43395.6 | 337412.0 |
| `forward_backward_eager_tracked` | 1 | `libtorch-cpp` | 53360.8 | 447499.8 |
| `forward_backward_eager_tracked` | 8 | `tenferro-rs` | 44388.0 | 349623.2 |
| `forward_backward_eager_tracked` | 8 | `libtorch-cpp` | 54395.5 | 451716.6 |

## Host state

```yaml
hostname: EVO-X2
platform: Linux-7.0.0-44-generic-x86_64-with-glibc2.39
cpu_model: AMD RYZEN AI MAX+ 395 w/ Radeon 8060S
logical_cpus: 16
affinity:
- 0
- 1
- 2
- 3
- 4
- 5
- 6
- 7
- 8
- 9
- 10
- 11
- 12
- 13
- 14
- 15
boot_id: 6664c5f0-1b7b-4499-b340-62e702004da3
scaling_governors:
- performance
scaling_drivers:
- amd-pstate-epp
boost: disabled
boost_source: /sys/devices/system/cpu/cpufreq/boost
cpuinfo_min_khz: '625000'
cpuinfo_max_khz: '3000000'
loadavg: 2.75 3.19 1.48 1/457 2649808
```
