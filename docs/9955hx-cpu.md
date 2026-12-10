# Manual Ryzen 9 9955HX collection

Use `ryzen-9955hx-cpu` for the 16-core Ryzen 9 9955HX. It has 32
logical CPUs, one NUMA node, and two 32 MiB L3 domains.

| Threads | Measured CPUs | Observer CPUs |
| --- | --- | --- |
| 1 | `0` | `8-15,24-31` |
| 4 | `0-3` | `8-15,24-31` |
| 8 | `0-7` | `8-15,24-31` |

Move the launcher and any on-host observer to the observer set before
collection. Leave the measured cores and their SMT siblings (CPUs 0–7 and
16–23) quiet for the full run. The CPU devcontainer uses the same host
topology. Build and prepare dependencies before collection.

Record `cpupower -c 0-7 frequency-info` on the host before and after the run.
This host's `amd-pstate-epp` driver reports boost through `cpupower`; the
global `cpufreq/boost` file is absent on its current kernel. Check governor,
energy-performance preference, and boost state for repeat runs.

The first manual suite uses the pinned tenferro-rs checkout and the standard
effort of the full `cpu/session_matrix` manifest:

```bash
devcontainer exec --workspace-folder . taskset -c 8-15,24-31 bash -c '
  export RUSTC_WRAPPER=
  cargo build --locked --release --no-default-features --features native --bin benchmark_cpu_session
'
devcontainer exec --workspace-folder . taskset -c 8-15,24-31 bash -c '
  export RUSTC_WRAPPER= BENCHMARK_TARGET_PROFILE=ryzen-9955hx-cpu
  export BENCH_COVERAGE=full BENCH_EFFORT=standard
  export BENCH_SESSION_BINARY="$PWD/target/release/benchmark_cpu_session"
  ./scripts/run_cpu_session.sh 1 4 8
'
```

A manual run records raw results under
`data/results/ryzen-9955hx-cpu/cpu/session_matrix/`. Keep the host power
snapshots with the record. The profile is optional until its CPU publication
has been reviewed. The affinity table is generated from the shared
campaign-toolkit profile. In the preparation checkout the candidate definition
lives in `extern/campaign-toolkit`. Use
`PYTHONPATH="$PWD/extern/campaign-toolkit" .venv/bin/python scripts/sync_pinning_rows.py --check`
there until the benchmark dependency names a toolkit revision carrying the
profile.
