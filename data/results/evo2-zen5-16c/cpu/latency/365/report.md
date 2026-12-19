# CPU latency: eager per-op overhead, f32 [2,2] exp vs LibTorch C++

- Suite: `cpu/latency`
- Host: `EVO-X2` — AMD RYZEN AI MAX+ 395 w/ Radeon 8060S
- Threads: [1, 8] (`at::set_num_threads`, tenferro thread budget recorded per run)
- Governor: `performance`; boost: **disabled** (recorded, not changed)
- tenferro-rs: `52861eea99e507c87c6e1d780b6b3b1df8e39ab2`
- LibTorch: `2.7.0+cpu` (build: `cpu`)
- Raw run: `data/results/evo2-zen5-16c/cpu/latency/365`

Fixed case from `tenferro-rs#2775/#3082`. Each sample is a chain of N forward `exp` calls on f32 `[2,2]`. The combined tracked arm times the chain, scalar sum and backward in one interval; historical tracked-forward rows measure forward only. Per-op µs is the slope between N = 10 and N = 100. Inputs, engines, thread pools and eager runtimes stay outside the timer, as does graph construction for the backward-only diagnostic. Backends alternate inside the job for 3 rounds. Ratios are same-host only. N-exp f32 values overflow; validation checks one exp (and the one-op grad) on the fixed input.

The LibTorch inference-mode op call includes ATen dispatch and allocation; its ratio is end-to-end.

| arm | threads | tenferro µs/op | LibTorch C++ µs/op | tenferro / LibTorch | rounds |
|---|---:|---:|---:|---:|---:|
| `forward_direct_vs_inference` | 1 | 0.463 | 0.624 | 0.743× | 3 |
| `forward_direct_vs_inference` | 8 | 0.472 | 0.622 | 0.759× | 3 |
| `forward_eager_untracked` | 1 | 0.645 | 0.700 | 0.922× | 3 |
| `forward_eager_untracked` | 8 | 0.637 | 0.713 | 0.893× | 3 |
| `forward_backward_eager_tracked` | 1 | 3.228 | 4.337 | 0.744× | 3 |
| `forward_backward_eager_tracked` | 8 | 3.327 | 4.362 | 0.763× | 3 |

Backward breakdown (not an arm), 1T: tenferro 2.391 µs/op, LibTorch C++ 2.844 µs/op, tenferro / LibTorch 0.841×. This backward-only slope is diagnostic and is not added to any arm.

Backward breakdown (not an arm), 8T: tenferro 2.479 µs/op, LibTorch C++ 2.868 µs/op, tenferro / LibTorch 0.864×. This backward-only slope is diagnostic and is not added to any arm.

## Report-only ratio gates

The `tenferro-rs#2775` goal is `tenferro / LibTorch <= 1.0`. These rows are report-only and never fail the run.

| case | max ratio | measured ratio | status |
|---|---:|---:|---|
| `forward_backward_eager_tracked_t1` | 1.00× | 0.74× | `met` |
| `forward_backward_eager_tracked_t8` | 1.00× | 0.76× | `met` |
| `forward_direct_vs_inference_t1` | 1.00× | 0.74× | `met` |
| `forward_direct_vs_inference_t8` | 1.00× | 0.76× | `met` |
| `forward_eager_untracked_t1` | 1.00× | 0.92× | `met` |
| `forward_eager_untracked_t8` | 1.00× | 0.89× | `met` |

## Observed CPU MHz after subprocess

`/proc/cpuinfo` `cpu MHz` read after each subprocess for all allocated CPUs (recorded, not during timing).

| threads | records | measured CPUs | measured min / median / max MHz | observer min / median / max MHz |
|---:|---:|---|---|---|
| 1 | 48 | `[0]` | 2970.2 / 2975.1 / 2979.1 | 2000.0 / 2000.0 / 2999.3 |
| 8 | 48 | `[0, 1, 2, 3, 4, 5, 6, 7]` | 2000.0 / 2935.8 / 2980.0 | 2000.0 / 2000.0 / 2998.3 |

Offline active-only check: threshold **2,850,000 kHz**. Exact 2,000,000 kHz (`scaling_min_freq`) readings in the raw thread and backend rows are treated as idle inspection samples, not failures. The count can vary per subprocess. This is a post-exit inference, not an in-timer clock measurement.

| threads | active readings | excluded idle readings | active min / median / max MHz | status |
|---:|---:|---:|---|---|
| 1 | 48 | 0 | 2970.2 / 2975.1 / 2979.1 | pass |
| 8 | 193 | 191 | 2934.5 / 2959.8 / 2980.0 | pass |

## Per-N medians (ns per chain)

| arm | threads | backend | N=10 | N=100 |
|---|---:|---|---:|---:|
| `forward_direct_vs_inference` | 1 | `tenferro-rs` | 4839.4 | 46568.4 |
| `forward_direct_vs_inference` | 1 | `libtorch-cpp` | 6532.6 | 62671.4 |
| `forward_direct_vs_inference` | 8 | `tenferro-rs` | 4700.7 | 47233.2 |
| `forward_direct_vs_inference` | 8 | `libtorch-cpp` | 6512.2 | 62465.5 |
| `forward_eager_untracked` | 1 | `tenferro-rs` | 6423.6 | 64406.1 |
| `forward_eager_untracked` | 1 | `libtorch-cpp` | 7418.7 | 70381.3 |
| `forward_eager_untracked` | 8 | `tenferro-rs` | 6504.4 | 64016.7 |
| `forward_eager_untracked` | 8 | `libtorch-cpp` | 7453.1 | 71655.1 |
| `forward_backward_eager_tracked` | 1 | `tenferro-rs` | 43001.4 | 333732.5 |
| `forward_backward_eager_tracked` | 1 | `libtorch-cpp` | 52966.4 | 443256.8 |
| `forward_backward_eager_tracked` | 8 | `tenferro-rs` | 44448.6 | 343831.1 |
| `forward_backward_eager_tracked` | 8 | `libtorch-cpp` | 53427.0 | 445990.8 |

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
loadavg: 3.99 3.25 1.84 1/451 2206510
```
