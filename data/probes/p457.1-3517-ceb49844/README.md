# p457.1 — keyaki probe for `tensor4all/tenferro-rs#3517` (very wide f64 CPU `dot_general` projections and `#3527` + `t4a-private-gemm-x86#71` repairs)

## Goal

Reproduce and measure the very wide dense column-major `f64` projection workload from [tensor4all/tenferro-rs#3517](https://github.com/tensor4all/tenferro-rs/issues/3517) (`[500, 2000] × [2000, 250000]`, no batch, no transpose; ~5 GiB working set) and its controls on a controlled single-socket 64-core AMD EPYC 7702P host (`keyaki`, 60 CPUs allowed), comparing:

1. The baseline release reported in `#3517` (`tenferro-cpu 0.19.1` from crates.io),
2. Current `tensor4all/tenferro-rs` `main`,
3. The `#3527` parallel first-touch repair alone (`tenferro-rs` PR #3529),
4. The `t4a-private-gemm-x86#71` wide-only strip-claim repair alone (`prototype/71-first-touch`), and
5. Both repairs combined (`#3527` + `#71`),

across all four requested arms (`a_dot_fresh`, `b_dot_into`, `c_panels_into`, `d_colmat_direct`) with elapsed time, `getrusage` minor page faults, selected route, allocation behavior, full-output numerical error, and host/clock telemetry per row.

## Resolved Revisions (40-hex Git SHAs)

| build label | `tensor4all/tenferro-rs` | `tensor4all/t4a-private-gemm-x86` | role |
| --- | --- | --- | --- |
| `v0191` | crates.io `tenferro-cpu = "=0.19.1"`, `tenferro-tensor = "=0.19.1"`, `cpueinsum = "=0.21.0"`, `tcontract = "=0.23.0"`, `colmat = "=0.37.1"`, `threadteam = "=0.7.6"` (no Git SHA; registry checksums locked in `locks/Cargo.v0191.lock`) | crates.io `t4a-private-gemm-x86 = 0.1.35` | Issue `#3517` release baseline |
| `main_125a5d6a` | `125a5d6a03eb3631ade7340828cff7076421f0e7` (`main`, PR #3542 `strided-* 0.19.7` pins) | crates.io `t4a-private-gemm-x86 = 0.1.35` | Current `main` unrepaired baseline |
| `pr3529_ceb49844` | `ceb498444097f5a8b0bc3e494ea614bfcddf5666` (PR #3529 `pi-deepseek-evo/3527-parallel-first-touch-main`, base `fe8ea54f856cb3fc66ad4168a4fc90422310e2fa`) | crates.io `t4a-private-gemm-x86 = 0.1.35` | `#3527` repair alone (contraction-only fresh-output parallel first-touch, `>= 1 MiB`, `depth > 64`) |
| `main_gemm71` | `125a5d6a03eb3631ade7340828cff7076421f0e7` (`main`) | `ca46e8966ba9e8b710097c7421111ec6fdc6184b` (`prototype/71-first-touch`, wide-only default strip claim `ncols >= 2*nrows`, `strips >= 4*dom_width`, base `b2a85d0fcb46693be863720ecebe1c8323e03574`) | `#71` repair alone |
| `pr3529_gemm71` | `ceb498444097f5a8b0bc3e494ea614bfcddf5666` (PR #3529) | `ca46e8966ba9e8b710097c7421111ec6fdc6184b` (`prototype/71-first-touch`) | Both `#3527` and `#71` repairs combined |

## Host & Submission Policy

- **Host:** `keyaki` (AMD EPYC 7702P, 1 socket, 64 cores, SMT off, 1 NUMA node, 251 GiB RAM), submitted exclusively through `lab-job -w keyaki -t 60` from `primerose`.
- **Slurm allocation:** 60 CPUs max (`Cpus_allowed_list=0-59`; partition `cpu` rejects `--exclusive` and 64 CPUs; requesting 60 CPUs keeps other jobs off the node).
- **Environment:** `OMP_NUM_THREADS=1`, `MKL_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`, `RAYON_NUM_THREADS=1`, `MALLOC_ARENA_MAX=4`.
- **Build:** Release mode (`cargo build --release`) compiled inside the `keyaki` job for all 5 builds from `probe_3517/src/main.rs` with per-build manifests `probe_3517/Cargo.<build>.toml`.
- **Suite integration note:** Checked `benchmarks/cpu/einsum.yaml` and `benchmarks/cpu/perf_issues.yaml`. `cpu/einsum` is a multi-backend (PyTorch/JAX/OMEinsum/Tenferro trace+eager) suite run on nightly hosted CI and `evo2` (30 GiB RAM), and `cpu/perf_issues` is generated for `src/bin/perf_issue_case.rs` against `extern/tenferro-rs`. Neither is a standalone 5 GiB / 60-thread contraction case list, so no second schema was invented and the case lives as a self-contained probe crate here under `data/probes/p457.1-3517-ceb49844/`.

## Predeclared Protocol (Timing, Noise, Correctness)

Following `PERFORMANCE_TIPS.md#performance-gated-experiment-protocol`:

1. **Timing boundary:**
   - Untimed setup: `CpuEngine` / `Pool` creation, target-`(m, k)` warmup of `d`, `b`, and `c` (so every worker thread's `SERIAL_ENGINE` and `t4a-private-gemm-x86` packing buffers are initialized before `rep 0`), deterministic synthetic `A` (`m×k`) and `B` (`k×n`, 1-thread first-touch) allocation, reference product `C_ref` via `colmat::matmul`, and pre-touched `C_work` allocation.
   - Between timed repeats of `b`, `c`, `d`, `C_work` is filled with a finite sentinel (`1.23456789e9`) outside the timer to keep all pages physically backed while ensuring every element is overwritten.
   - Inside the timer: only the declared operation (including fresh output allocation for `a_dot_fresh` after `engine.reset_buffer_pool()`) and completion synchronization.
   - One cell (`build × shape × threads`) per process invocation so all OS memory/allocations are freed cleanly between cells.
2. **Repetition and pairing:**
   - Each cell alternates arm order (`fwd`: `a, b, c, d`; `rev`: `d, c, b, a`) across repeats.
   - `repeats = 5` for all multi-thread cells (`8, 16, 32, 60T`) on hero and control shapes; `repeats = 3` for `1T` controls and the `500x65x250000` 60T boundary control; `repeats = 2` (`fwd` + `rev`) for `1T` `500x2000x250000` (~19.2 s/call).
   - Primary summary statistic: median wall time (`med_ms`), IQR (`iqr_ms`), median GF/s, and median `getrusage(RUSAGE_SELF)` minor page faults (`ru_minflt`, cross-checked against `/proc/self/stat` `proc_minflt`).
3. **Host-noise & validity criteria (predeclared):**
   - `boost == 0`, `governor == performance`, `cpus_allowed == 0-59`.
   - `mhz_med` across `cpus_allowed` within `[1980, 2020] MHz`.
   - No foreign job sharing `keyaki` (60-CPU Slurm allocation); `loadavg_1m` recorded per row.
   - If any validity gate fails, the affected run is classified `INCONCLUSIVE` rather than selectively filtered.
4. **Correctness criteria (predeclared):**
   - Every timed output of `a`, `b`, `c`, and `d` is compared element-by-element (outside the timer) against `C_ref` (`d_colmat_direct`).
   - Hard assertion: `max_rel_diff < 1e-12` and all output entries finite (`max_abs_diff` and `max_rel_diff` recorded per row).
5. **Acceptance / regression targets:**
   - Fresh output `500x2000x250000` at 16/32/60T with repairs: `ru_minflt / c_pages <= 1.05` (eliminating the ~19.4× minor page-fault amplification).
   - Touched controls (`2000x2000x2000`, `500x2000x4096`, `500x2000x62500`, `500x2000x10741`, `500x2000x250000`): no `b_dot_into` regression `> 3%` vs `main_125a5d6a`.

## Cell List

- **Shapes (`MxKxN`, `f64`, column-major, no batch, no transpose):**
  - Hero: `500x2000x250000` (`A` 7.6 MiB, `B` 3.73 GiB, `C` 953.7 MiB = 244,141 × 4 KiB pages; 500 GFLOP)
  - Intermediate control: `500x2000x62500` (`C` 238.4 MiB = 61,036 pages)
  - Short final panel control: `500x2000x10741` (`C` 41.0 MiB = 10,490 pages; at 60T `panel_w = ceil(10741/180) = 60`, `last_w = 1`)
  - Narrow control: `500x2000x4096` (`C` 15.6 MiB = 4,000 pages)
  - Square control: `2000x2000x2000` (`C` 30.5 MiB = 7,813 pages)
  - Strip-claim boundary control: `500x65x250000` at 60T (`C` 244,141 pages, `depth = 65 > 64`)
- **Threads:** `1, 8, 16, 32, 60` (`keyaki` max allowed is 60 CPUs; `500x65x250000` at 60T only)
- **Variants (arms):**
  - `a_dot_fresh`: `CpuEngine::dot_general_read` after `engine.reset_buffer_pool()` (fresh unbacked output)
  - `b_dot_into`: `CpuEngine::dot_general_read_into` into pre-touched reused destination
  - `c_panels_into`: contiguous column panels of width `ceil(n / (3 * threads))`, serial `CpuEngine::serial().dot_general_read_into` on disjoint output slices of the same pre-touched destination
  - `d_colmat_direct`: direct `colmat::linalg::matmul::matmul` (`Par::Team` / `Par::Seq`) into the same pre-touched destination
- **Builds:** `v0191`, `main_125a5d6a`, `pr3529_ceb49844`, `main_gemm71`, `pr3529_gemm71` (5 builds × (5 shapes × 5 threads + 1 boundary cell) = 130 process cells × 4 arms).

## Dry-Run Validation (Job `19121`, `keyaki`)

Dry-run job `p457-1-3517-dry` (`lab-job -w keyaki -t 15`, Slurm job `19121`, `COMPLETED` exit `0` in `7m50s`) compiled all 5 release builds from scratch (`405.6 s` total build time) and ran `2000x2000x2000` (square) and `500x2000x4096` (narrow) at `60T` (`repeats=2`, 80 rows):

- Host checks: `keyaki`, `Cpus_allowed_list=0-59`, `boost=0`, `governor=performance`, `mhz_med=1999.9–2000.0 MHz`, `act50=60`.
- Correctness: `80 / 80` rows exact `max_abs_diff = 0.000000e0`, `max_rel_diff = 0.000000e0`.
- Early signal at 60T:
  - `2000x2000x2000` (`7,813` pages): `a_dot_fresh` drops from `124 ms` (`116k` faults = `14.9×`) on `v0191` / `main_125a5d6a` / `main_gemm71` to `21.3 ms` (`7,812` faults = `1.00×`) on `pr3529_ceb49844` / `pr3529_gemm71`; `b_dot_into` stays `19.4–20.3 ms` across all 5 builds (no square regression in `#71`).
  - `500x2000x4096` (`4,000` pages): `a_dot_fresh` drops from `74 ms` (`77.7k` faults = `19.4×`) on `v0191` / `main_125a5d6a` / `main_gemm71` to `10.8 ms` (`4,000` faults = `1.00×`) on `pr3529_ceb49844` / `pr3529_gemm71`.
- Harness fix caught by dry run: `c_panels_into` `rep 0` initially faulted per-worker `SERIAL_ENGINE` packing buffers (`35.9k` faults on `rep 0` vs `8` on `rep 1`); fixed before the full run by adding an untimed target-`(m, k)` warmup of `run_arm_c`.

## Results Table

*Full `keyaki` run (`p457-1-3517-full`) submitted detached; harvest turn populates the full tables, lockfiles, and raw rows.*

## What Is Not Covered

- Multi-socket / multi-NUMA hosts (e.g., dual-socket EPYC 7763 at 128 threads, 8 NUMA domains) — `keyaki` is single-socket, 1 NUMA node, max 60 CPUs allowed by Slurm.
- `64`-thread oversubscription (excluded because `keyaki` partition `cpu` caps jobs at 60 CPUs).
- `redesign/one-route` PR #3530 (measured separately in `data/probes/p428.1-keyaki-firsttouch/`).
- Non-`f64` dtypes, batched/transposed contractions, and `TENFERRO_FIRST_TOUCH_MODE=madvise` overrides.
