# CPU latency: eager per-op overhead, f32 [2,2] exp vs LibTorch C++

- Suite: `cpu/latency`
- Host: `EVO-X2` — AMD RYZEN AI MAX+ 395 w/ Radeon 8060S
- Threads: [1, 8] (`at::set_num_threads`, tenferro thread budget recorded per run)
- Governor: `performance`; boost: **disabled** (recorded, not changed)
- tenferro-rs: `4a9a7fdca885c1717fdf5a7c7c6246920e796dcd`
- LibTorch: `2.7.0+cpu` (build: `cpu`)
- Raw run: `data/results/evo2-zen5-16c/cpu/latency/593`

Fixed case from `tenferro-rs#2775/#3082`. Each sample is a chain of N forward `exp` calls on f32 `[2,2]`. The combined tracked arm times the chain, scalar sum and backward in one interval; historical tracked-forward rows measure forward only. Per-op µs is the slope between N = 10 and N = 100. Inputs, engines, thread pools and eager runtimes stay outside the timer, as does graph construction for the backward-only diagnostic. Backends alternate inside the job for 3 rounds. Ratios are same-host only. N-exp f32 values overflow; validation checks one exp (and the one-op grad) on the fixed input.

The LibTorch inference-mode op call includes ATen dispatch and allocation; its ratio is end-to-end.

| arm | threads | tenferro µs/op | LibTorch C++ µs/op | tenferro / LibTorch | rounds |
|---|---:|---:|---:|---:|---:|
| `forward_direct_vs_inference` | 1 | 0.487 | 0.613 | 0.794× | 3 |
| `forward_direct_vs_inference` | 8 | 0.490 | 0.615 | 0.796× | 3 |
| `forward_eager_untracked` | 1 | 0.683 | 0.689 | 0.992× | 3 |
| `forward_eager_untracked` | 8 | 0.680 | 0.697 | 0.976× | 3 |
| `forward_backward_eager_tracked` | 1 | 3.248 | 4.332 | 0.750× | 3 |
| `forward_backward_eager_tracked` | 8 | 3.331 | 4.362 | 0.764× | 3 |

Backward breakdown (not an arm), 1T: tenferro 2.474 µs/op, LibTorch C++ 2.872 µs/op, tenferro / LibTorch 0.861×. This backward-only slope is diagnostic and is not added to any arm.

Backward breakdown (not an arm), 8T: tenferro 2.458 µs/op, LibTorch C++ 2.876 µs/op, tenferro / LibTorch 0.855×. This backward-only slope is diagnostic and is not added to any arm.

## Report-only ratio gates

The `tenferro-rs#2775` goal is `tenferro / LibTorch <= 1.0`. These rows are report-only and never fail the run.

| case | max ratio | measured ratio | status |
|---|---:|---:|---|
| `forward_backward_eager_tracked_t1` | 1.00× | 0.75× | `met` |
| `forward_backward_eager_tracked_t8` | 1.00× | 0.76× | `met` |
| `forward_direct_vs_inference_t1` | 1.00× | 0.79× | `met` |
| `forward_direct_vs_inference_t8` | 1.00× | 0.80× | `met` |
| `forward_eager_untracked_t1` | 1.00× | 0.99× | `met` |
| `forward_eager_untracked_t8` | 1.00× | 0.98× | `met` |

## Observed CPU MHz after subprocess

`/proc/cpuinfo` `cpu MHz` read after each subprocess for all allocated CPUs (recorded, not during timing).

| threads | records | measured CPUs | measured min / median / max MHz | observer min / median / max MHz |
|---:|---:|---|---|---|
| 1 | 48 | `[0]` | 2963.9 / 2980.7 / 2986.2 | 2000.0 / 2000.0 / 2993.8 |
| 8 | 48 | `[0, 1, 2, 3, 4, 5, 6, 7]` | 2000.0 / 2937.1 / 2983.2 | 2000.0 / 2000.0 / 2992.5 |

Offline active-only check: threshold **2,850,000 kHz**. Exact 2,000,000 kHz (`scaling_min_freq`) readings in the raw thread and backend rows are treated as idle inspection samples, not failures. The count can vary per subprocess. This is a post-exit inference, not an in-timer clock measurement.

| threads | active readings | excluded idle readings | active min / median / max MHz | status |
|---:|---:|---:|---|---|
| 1 | 48 | 0 | 2963.9 / 2980.7 / 2986.2 | pass |
| 8 | 208 | 176 | 2931.8 / 2958.0 / 2983.2 | pass |

## Per-N medians (ns per chain)

| arm | threads | backend | N=10 | N=100 |
|---|---:|---|---:|---:|
| `forward_direct_vs_inference` | 1 | `tenferro-rs` | 4773.0 | 48618.5 |
| `forward_direct_vs_inference` | 1 | `libtorch-cpp` | 6428.6 | 61644.2 |
| `forward_direct_vs_inference` | 8 | `tenferro-rs` | 4803.7 | 48919.1 |
| `forward_direct_vs_inference` | 8 | `libtorch-cpp` | 6404.1 | 61775.4 |
| `forward_eager_untracked` | 1 | `tenferro-rs` | 6711.4 | 68212.2 |
| `forward_eager_untracked` | 1 | `libtorch-cpp` | 7345.8 | 69341.6 |
| `forward_eager_untracked` | 8 | `tenferro-rs` | 6797.7 | 68014.0 |
| `forward_eager_untracked` | 8 | `libtorch-cpp` | 7359.5 | 70077.8 |
| `forward_backward_eager_tracked` | 1 | `tenferro-rs` | 42861.7 | 335085.2 |
| `forward_backward_eager_tracked` | 1 | `libtorch-cpp` | 53138.4 | 442984.9 |
| `forward_backward_eager_tracked` | 8 | `tenferro-rs` | 44261.5 | 344019.3 |
| `forward_backward_eager_tracked` | 8 | `libtorch-cpp` | 53246.0 | 446189.8 |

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
loadavg: 0.11 0.97 0.98 1/456 2412082
```
