# tenferro-benchmark

Timing policy: [timing policy revision 2](docs/timing-policy.md); short operations use
[many operations in one session](docs/short-operation-sessions.md).

Benchmark suite for [tenferro-rs](https://github.com/tensor4all/tenferro-rs),
comparing tenferro against PyTorch, JAX, Julia, HPTT, cuTENSOR, and other
reference backends on CPU and GPU workloads.

## Latest Results

The canonical published CPU and GPU profiles are **`evo2-zen5-16c`** (AMD Ryzen AI MAX+
395 on the Slurm-managed `evo2` host, `PINNED_PLACEMENT=allocated`; see
[docs/zen5-cpu-runner.md](docs/zen5-cpu-runner.md)) and **`nvidia-gpu`**
(NVIDIA A100). The automated GitHub-hosted CPU workflows (`benchmark-nightly-linux-cpu`
-> **`amd-cpu`**, `benchmark-nightly-mac-cpu` -> **`mac-cpu`**) are published on
GitHub Pages in a separate **"GitHub-hosted runners (reference only)"** section
(overview and latency overview pages under `hosted/<profile>/`, suite pages under
`<profile>/cpu/`) and are kept separate from the canonical
dedicated-hardware pages and this README table. **`ryzen-9955hx-cpu`** (AMD Ryzen 9
9955HX, pinned 1/4/8-thread rows; [docs/9955hx-cpu.md](docs/9955hx-cpu.md)) is kept
under [`result/ryzen-9955hx-cpu/`](result/ryzen-9955hx-cpu/) as a manual reference
profile, and historical profiles (`zen5-cpu`, `mac-gpu`) remain in `result/` and
git history.

- Live pages, generated in CI on every deploy: <https://tensor4all.org/tenferro-benchmark/>
  (landing page, per-suite pages, and a per-commit
  [history](https://tensor4all.org/tenferro-benchmark/history.html)).
- Source of truth (never duplicated into this README): the tracked reports under
  [`result/evo2-zen5-16c/`](result/evo2-zen5-16c/) and [`result/nvidia-gpu/`](result/nvidia-gpu/).
  Each file is the latest report for one `target_profile` x `suite_id` pair;
  the table below is generated from them
  (`scripts/generate_readme_results.py`, checked by CI).

The table is ordered by what each page measures, so the throughput pages come
first:

1. **Throughput and large-matrix pages** - steady-state operation cost of the
   per-suite reports, including every suite that declares `regime: throughput`.
2. **Per-call latency and overhead pages** - `regime: latency`. Small shapes whose
   cost is dominated by launch and synchronization rather than by kernel work.
   They are not the headline, and their numbers are never comparable with, or
   averaged together with, the throughput rows of group 1.
3. **Diagnostic and investigation reports** - pages without their own suite
   declaration; they answer a specific question rather than measure a suite.

<!-- results:begin -->
| Target profile | Suite | Report |
|---|---|---|
| `evo2-zen5-16c` | `cpu/cpu_ops` | [result/evo2-zen5-16c/cpu/cpu_ops.md](result/evo2-zen5-16c/cpu/cpu_ops.md) |
| `evo2-zen5-16c` | `cpu/einsum` | [result/evo2-zen5-16c/cpu/einsum.md](result/evo2-zen5-16c/cpu/einsum.md) |
| `evo2-zen5-16c` | `cpu/fft` | [result/evo2-zen5-16c/cpu/fft.md](result/evo2-zen5-16c/cpu/fft.md) |
| `evo2-zen5-16c` | `cpu/linalg_jvp_vjp` | [result/evo2-zen5-16c/cpu/linalg_jvp_vjp.md](result/evo2-zen5-16c/cpu/linalg_jvp_vjp.md) |
| `evo2-zen5-16c` | `cpu/public_api` | [result/evo2-zen5-16c/cpu/public_api.md](result/evo2-zen5-16c/cpu/public_api.md) |
| `evo2-zen5-16c` | `cpu/sampled_einsum` | [result/evo2-zen5-16c/cpu/sampled_einsum.md](result/evo2-zen5-16c/cpu/sampled_einsum.md) |
| `evo2-zen5-16c` | `cpu/latency` | [result/evo2-zen5-16c/cpu/latency.md](result/evo2-zen5-16c/cpu/latency.md) |
| `evo2-zen5-16c` | `cpu/overhead_smoke` | [result/evo2-zen5-16c/cpu/overhead_smoke.md](result/evo2-zen5-16c/cpu/overhead_smoke.md) |
| `evo2-zen5-16c` | `cpu/perf_issues` | [result/evo2-zen5-16c/cpu/perf_issues.md](result/evo2-zen5-16c/cpu/perf_issues.md) |
| `evo2-zen5-16c` | `cpu/session_matrix` | [result/evo2-zen5-16c/cpu/session_matrix.md](result/evo2-zen5-16c/cpu/session_matrix.md) |
| `evo2-zen5-16c` | `cpu/small_work` | [result/evo2-zen5-16c/cpu/small_work.md](result/evo2-zen5-16c/cpu/small_work.md) |
| `nvidia-gpu` | `gpu/dense` | [result/nvidia-gpu/gpu/dense.md](result/nvidia-gpu/gpu/dense.md) |
| `nvidia-gpu` | `gpu/dense_throughput` | [result/nvidia-gpu/gpu/dense_throughput.md](result/nvidia-gpu/gpu/dense_throughput.md) |
| `nvidia-gpu` | `gpu/einsum` | [result/nvidia-gpu/gpu/einsum.md](result/nvidia-gpu/gpu/einsum.md) |
| `nvidia-gpu` | `gpu/elementwise` | [result/nvidia-gpu/gpu/elementwise.md](result/nvidia-gpu/gpu/elementwise.md) |
| `nvidia-gpu` | `gpu/fft` | [result/nvidia-gpu/gpu/fft.md](result/nvidia-gpu/gpu/fft.md) |
| `nvidia-gpu` | `gpu/isolated_ops` | [result/nvidia-gpu/gpu/isolated_ops.md](result/nvidia-gpu/gpu/isolated_ops.md) |
| `nvidia-gpu` | `gpu/linalg_ad_latency` | [result/nvidia-gpu/gpu/linalg_ad_latency.md](result/nvidia-gpu/gpu/linalg_ad_latency.md) |
| `nvidia-gpu` | `gpu/linalg_ad_throughput` | [result/nvidia-gpu/gpu/linalg_ad_throughput.md](result/nvidia-gpu/gpu/linalg_ad_throughput.md) |
| `nvidia-gpu` | `gpu/linalg_jvp_vjp` | [result/nvidia-gpu/gpu/linalg_jvp_vjp.md](result/nvidia-gpu/gpu/linalg_jvp_vjp.md) |
| `nvidia-gpu` | `gpu/linalg_public_api_throughput` | [result/nvidia-gpu/gpu/linalg_public_api_throughput.md](result/nvidia-gpu/gpu/linalg_public_api_throughput.md) |
| `nvidia-gpu` | `gpu/lstsq` | [result/nvidia-gpu/gpu/lstsq.md](result/nvidia-gpu/gpu/lstsq.md) |
| `nvidia-gpu` | `gpu/nn` | [result/nvidia-gpu/gpu/nn.md](result/nvidia-gpu/gpu/nn.md) |
| `nvidia-gpu` | `gpu/permutation` | [result/nvidia-gpu/gpu/permutation.md](result/nvidia-gpu/gpu/permutation.md) |
| `nvidia-gpu` | `gpu/reuse_contraction` | [result/nvidia-gpu/gpu/reuse_contraction.md](result/nvidia-gpu/gpu/reuse_contraction.md) |
| `nvidia-gpu` | `gpu/sparse` | [result/nvidia-gpu/gpu/sparse.md](result/nvidia-gpu/gpu/sparse.md) |
| `nvidia-gpu` | `gpu/structural` | [result/nvidia-gpu/gpu/structural.md](result/nvidia-gpu/gpu/structural.md) |
| `nvidia-gpu` | `gpu/tensornetwork` | [result/nvidia-gpu/gpu/tensornetwork.md](result/nvidia-gpu/gpu/tensornetwork.md) |
| `nvidia-gpu` | `gpu/linalg_public_api_latency` | [result/nvidia-gpu/gpu/linalg_public_api_latency.md](result/nvidia-gpu/gpu/linalg_public_api_latency.md) |
| `nvidia-gpu` | `gpu/perf_issues` | [result/nvidia-gpu/gpu/perf_issues.md](result/nvidia-gpu/gpu/perf_issues.md) |
| `nvidia-gpu` | `gpu/command_wall` | [result/nvidia-gpu/gpu/command_wall.md](result/nvidia-gpu/gpu/command_wall.md) |
| `nvidia-gpu` | `gpu/compare_lifetime` | [result/nvidia-gpu/gpu/compare_lifetime.md](result/nvidia-gpu/gpu/compare_lifetime.md) |
| `nvidia-gpu` | `gpu/compare_lifetime_counters` | [result/nvidia-gpu/gpu/compare_lifetime_counters.md](result/nvidia-gpu/gpu/compare_lifetime_counters.md) |
| `nvidia-gpu` | `gpu/linalg_capability` | [result/nvidia-gpu/gpu/linalg_capability.md](result/nvidia-gpu/gpu/linalg_capability.md) |
| `nvidia-gpu` | `gpu/perf_issues_aa` | [result/nvidia-gpu/gpu/perf_issues_aa.md](result/nvidia-gpu/gpu/perf_issues_aa.md) |
| `nvidia-gpu` | `gpu/perf_issues_paired` | [result/nvidia-gpu/gpu/perf_issues_paired.md](result/nvidia-gpu/gpu/perf_issues_paired.md) |
| `nvidia-gpu` | `gpu/routine_command_wall` | [result/nvidia-gpu/gpu/routine_command_wall.md](result/nvidia-gpu/gpu/routine_command_wall.md) |
| `nvidia-gpu` | `gpu/routine_controls` | [result/nvidia-gpu/gpu/routine_controls.md](result/nvidia-gpu/gpu/routine_controls.md) |
| `nvidia-gpu` | `gpu/routine_coverage` | [result/nvidia-gpu/gpu/routine_coverage.md](result/nvidia-gpu/gpu/routine_coverage.md) |
| `nvidia-gpu` | `gpu/routine_workflow` | [result/nvidia-gpu/gpu/routine_workflow.md](result/nvidia-gpu/gpu/routine_workflow.md) |
| `nvidia-gpu` | `gpu/shape_stream` | [result/nvidia-gpu/gpu/shape_stream.md](result/nvidia-gpu/gpu/shape_stream.md) |
<!-- results:end -->

The [CUDA public API suites](docs/gpu-public-api-suite.md) add FFT, NN, isolated
operations, structural operations, linear algebra and output reuse comparisons
with PyTorch and JAX. Their family reports live under `result/nvidia-gpu/gpu/`.

Raw runs (per-timestamp `run.yaml` + machine-readable outputs) are written to
`data/results/<target_profile>/<suite_id>/<timestamp>/`; the tracked report in
`result/` is generated from the explicitly selected raw runs. See
[docs/results.md](docs/results.md) for the full layout.

A live dashboard is published to GitHub Pages at
<https://tensor4all.org/tenferro-benchmark/> (`scripts/generate_dashboard.py`).
It reads machine-readable `result/<profile>/<suite>.summary.json` sidecars
written next to each maintained report (schema `summary-schema-v1` /
`summary-schema-v2`), shows the canonical dedicated-hardware profiles
(`evo2-zen5-16c`, `nvidia-gpu`) in the main sections and `history.html`, publishes
the GitHub-hosted nightly profiles (`amd-cpu`, `mac-cpu`) in a separate
reference-only section, and flags per-case anomalies. A CPU
sidecar is written by `scripts/regenerate_report_summaries.py --publish`, which
derives both the page and its summary from explicitly selected run directories;
`--check` re-derives every maintained page from the runs its summary records and
fails on a byte difference. Collection uploads raw
bundles; validated ingestion commits the published subset; Pages renders only
committed results. See [result ingestion and recovery](docs/result-ingestion.md).

## Prerequisites

All profiles:

- Rust toolchain (`cargo`).
- [uv](https://docs.astral.sh/uv/) for the Python environment (`uv sync`
  creates `.venv` from `pyproject.toml`).
- A tenferro-rs checkout at `extern/tenferro-rs` (or `TENFERRO_RS_DIR`) and a
  tenferro-sci-rs checkout at `extern/tenferro-sci-rs` (or
  `TENFERRO_SCI_RS_DIR`), cloned by `./scripts/setup_extern_deps.sh`; every
  `tenferro-*` dependency in `Cargo.toml` is a path into them (einsum and fft
  live in tenferro-sci-rs), so nothing builds before the script has run.
  Both are pinned by revision and must be version-compatible (see the
  `[patch.crates-io]` note in `Cargo.toml`): tenferro-sci-rs in
  `pins/tenferro-sci-rs.rev`, and tenferro-rs in `pins/tenferro-rs-build.rev`
  while the publication pin `pins/tenferro-rs.rev` stays at the recorded
  revision (without the build pin the script uses `pins/tenferro-rs.rev`).
  `TENFERRO_UPDATE=1` checks out those revisions
  (`TENFERRO_REF=<ref>` / `TENFERRO_SCI_RS_REF=<ref>` override the pins);
  without it the script reuses existing checkouts as they are, or clones the
  default branch. strided-perm / strided-view / threadteam come
  from crates.io (no strided-rs checkout is needed) and are recorded in
  `run.yaml` (`resolved_deps`). tenferro-rs 0.12 has one CPU backend
  (tenferro-rs #2608), so the build needs no BLAS/LAPACK prefix: the harness has
  no vendor provider to select, link or record.
- The tensor-network problem data, `extern/TensorNetworkBenchmarks`, is a git
  submodule. The setup script does not fetch it; clone with
  `--recurse-submodules` or run
  `git submodule update --init extern/TensorNetworkBenchmarks`.

For `mac-cpu`, run the "All profiles" commands directly on the host. For the
devcontainer profiles (`amd-cpu` / `nvidia-gpu`), run them
**inside the corresponding devcontainer** (`devcontainer exec ... bash -lc
'uv sync && ./scripts/setup_extern_deps.sh'`) — the container's `.venv` must be
built with the container's wheels (see the GPU note below).

Profile-specific:

- `evo2-zen5-16c`: maintained Slurm-managed CPU profile on `evo2` (AMD Ryzen AI
  MAX+ 395, 1 cell = 1 exclusive Slurm job). Bench host settings (SSH route,
  expected hostname, and work root) come from `campaign_toolkit/hosts.yaml`
  (default `evo2`). The Slurm drivers in `scripts/evo2/` resolve that default
  host and run over SSH; pass `--local`, or set `EVO2_SSH=""` (with no explicit
  `--host`/`--ssh-route`) for local execution on the default `evo2` target, and
  pass `--host <name>` and/or `--ssh-route <route>` to target another host. A
  host other than `evo2` keeps SSH unless `--local` is given. `EVO2_SSH` overrides `evo2`'s
  SSH route: an unregistered alias resolves to `evo2` (and checks `EVO-X2`),
  while a value matching another table host's name or alias selects that host.
  Targeting another host through an unregistered alias requires
  `--host <name> --ssh-route <alias>` (or that host's `ssh_route_env`, e.g.
  `EVO3_SSH` with `--host evo3`); an unregistered `--ssh-route` requires
  `--host <name>`. Weekly runs stay on `evo2`, and before/after comparisons
  refuse runs recorded on different hosts. See
  [evo2 Slurm workflow](docs/zen5-cpu-runner.md).
- `ryzen-9955hx-cpu`: optional manual reference 1/4/8-thread collection in the
  CPU devcontainer. See [9955HX manual reference](docs/9955hx-cpu.md).
- `mac-cpu`: runs natively (no Docker).
- `amd-cpu`: the [devcontainer CLI](https://github.com/devcontainers/cli)
  and Docker; tenferro uses its own faer-based kernels and PyTorch uses its
  wheel's MKL-backed provider.
- `nvidia-gpu`: the CUDA devcontainer under `.devcontainer/cuda/`.
- `cpu/permutation`, `cpu/public_api`, and `cpu/einsum` suites: Julia on
  `PATH` (e.g. [juliaup](https://github.com/JuliaLang/juliaup) or
  `brew install julia`) for the `julia-base`/`strided-jl` columns
  (`cpu/permutation`/`cpu/public_api`) and the `omeinsum-jl` column
  (`cpu/einsum`); the repo `Project.toml` pulls in JSON.jl, LinearAlgebra
  (stdlib), Strided.jl, and OMEinsum.jl via `Pkg.instantiate`. Without
  `julia`, those columns are skipped with a warning. For the HPTT
  column (present in the tracked latest `cpu/permutation` reports), also
  install cmake plus a C++ toolchain (macOS: `brew install cmake`) and pass
  `PERMUTATION_EXTRA_FEATURES=hptt`, because the `hptt` Cargo feature builds
  the vendored HPTT C++ library.

Workflow guides per platform:
[macOS CPU](docs/macos-cpu.md) ·
[Linux CPU devcontainer](docs/linux-devcontainer.md) ·
[NVIDIA GPU devcontainer](docs/gpu-devcontainer.md).

## Running the Benchmarks

### CPU einsum + ops (macOS, native)

`scripts/run_all.sh [NUM_THREADS]` runs the CPU einsum suite
(tenferro trace/eager vs PyTorch/JAX) plus the CPU ops microbenchmarks
(primal linalg, JVP/VJP, eager backward), and regenerates
`result/<target_profile>/cpu/{einsum,cpu_ops,linalg_jvp_vjp}.md`.
Passing multiple thread counts runs those main suites once per thread count,
then runs the FFT, public API, and permutation suites once over the same
thread-count list, regenerating all tracked CPU reports.

```bash
uv sync
./scripts/setup_extern_deps.sh
BENCHMARK_TARGET_PROFILE=mac-cpu ./scripts/run_all.sh 1
BENCHMARK_TARGET_PROFILE=mac-cpu ./scripts/run_all.sh 4
```

To regenerate all tracked `result/mac-cpu/cpu/*.md` reports in one sequential
orchestration, including FFT, public API, and permutation at 1T and 4T, run:

```bash
uv sync
./scripts/setup_extern_deps.sh
# Julia on PATH; for HPTT: brew install cmake (and a C++ toolchain)
PERMUTATION_EXTRA_FEATURES=hptt \
BENCHMARK_TARGET_PROFILE=mac-cpu ./scripts/run_all.sh 1 4
```

Quick smoke (one einsum instance, one timed run):

```bash
BENCHMARK_TARGET_PROFILE=mac-cpu \
BENCH_INSTANCE=bin_matmul_256 \
BENCH_RUNS=1 \
BENCH_WARMUPS=0 \
PUBLICATION_GATE_SUITE=small \
  ./scripts/run_all.sh 1
```

`BENCH_WARMUPS=0` does not remove the warmup: the einsum runners
(`src/main.rs`, `scripts/benchmark_python.py`,
`scripts/benchmark_einsum_omeinsum.jl`) always execute at least one untimed
run, so lazy first-execution setup is never timed, and their timing header
reports the count they executed. `BENCH_INSTANCE` narrows only the einsum
suite; this command still runs the CPU ops suite (skip it with
`SKIP_CPU_OPS=1`) and the follow-up suites that are on by default
(`RUN_SMALL_WORK_SUITE=0`, `RUN_PERF_ISSUES_SUITE=0` and
`RUN_OVERHEAD_SMOKE_SUITE=0` skip them).

Useful environment variables: `BENCH_INSTANCE` (restrict to one einsum
instance), `BENCH_RUNS` / `BENCH_WARMUPS` (iteration counts; at least one
warmup always runs),
`RUN_FFT_SUITE=0`, `RUN_PUBLIC_API_SUITE=0`, `RUN_SMALL_WORK_SUITE=0`,
`RUN_PERF_ISSUES_SUITE=0`, and `RUN_PERMUTATION_SUITE=0`
(skip one of the follow-up suites in a multi-thread-count `run_all.sh`
invocation; HPTT still needs `PERMUTATION_EXTRA_FEATURES=hptt`).

`BENCHMARK_RAW_ONLY=1` records a run and stops: every CPU runner closes the run
record after collection (the per-thread `case_status` files are merged into
`case_status.json` and `wall_command.json` reports the command time through
collection), and then renders nothing — no run report, no summary and no
`result/` page is written or replaced. Use it when the recordings are published
separately: `uv run python scripts/regenerate_report_summaries.py --publish
data/results/<profile>/cpu/<suite>/<timestamp>` renders the selected runs and
writes `result/<profile>/cpu/<suite>.md` plus its `.summary.json`, and
`--check` verifies every published page against the runs its summary names.

Note: a full or smoke `run_all.sh` invocation **overwrites** the tracked
latest reports under `result/<target_profile>/`. If you only ran a smoke
subset, restore them before committing
(`git checkout -- result/`).

### CPU einsum + ops (Linux devcontainer)

Same runner, executed inside the devcontainer from the host:

```bash
devcontainer up --workspace-folder .
devcontainer exec --workspace-folder . bash -lc '
  BENCHMARK_TARGET_PROFILE=amd-cpu ./scripts/run_all.sh 1'
```

### Small-work public API suite (`cpu/small_work`)

Reuses the 154 cases from `feat/95-small-work` (`38b9a83`): F64
add/einsum/solve/gather/reduce_sum and C64 einsum. Twelve further f64 einsum
cases carry explicit `subscripts` and `operand_shapes` and guard tenferro-rs
CPU fixes: `abcd,dbef->acef` at extent 4 (#1897, canonical-fallback fixed
cost), `ax,asb->xsb` at D=4, s=2 (#1899, prepared einsum dispatch) and
`ij,jk->ik` with 95x95 times 95x1 (#1904, in-session tiny GEMM). Each runs as
prepared `execute` (`prepared-repeat`), prepared `execute_into` into a
preallocated destination (`prepared-into-repeat`), the plain in-session
`dot_general_read_into` (`dot-general-into-shared`) and, as a diagnostic,
ordinary einsum (`concrete-shared`). Shared/prepared operation routes use one clock interval for at least 1024 operations.
Fresh-session, eager and compiled per-call routes are opt-in diagnostics.
No cross-library equivalents or automatic performance gates are added.

```bash
devcontainer up --workspace-folder .
devcontainer exec --workspace-folder . bash -lc '
  BENCHMARK_TARGET_PROFILE=amd-cpu ./scripts/run_small_work.sh 1 4'

# Selected case (also overwrites the latest report; run the full suite last):
devcontainer exec --workspace-folder . bash -lc '
  BENCH_INSTANCE=add_f64_concrete_fresh ./scripts/run_small_work.sh 1'
```

Follow the existing checkout-freshness policy in [AGENTS.md](AGENTS.md).
For a worktree whose Git directory is not mounted in the container, pass
`--remote-env BENCHMARK_COMMIT="$(git rev-parse HEAD)"` to `devcontainer exec`.
The CLI can also be invoked as `npx --yes @devcontainers/cli`.

`BENCH_INSTANCE` accepts comma-separated case IDs; list them using
`python scripts/suite_instances.py --suite-file benchmarks/cpu/small_work.yaml --format lines`.
The suite and `cpu/session_matrix` run by default in `run_all.sh` calls
(disable with `RUN_SMALL_WORK_SUITE=0`). Standalone collection avoids
rerunning other suites.

Numerical values, solve residuals, and applicable AD gradients are checked
outside timing. The report records batch-normalized median/IQR in ns, CoV,
chain totals versus per-operation normalization, and timing boundaries.
Preparation is excluded from prepared execution rows and measured separately.
Noisy rows remain visible. Failed cases have no latency and the runner exits
nonzero. Raw samples and metadata are retained under
`data/results/<target_profile>/cpu/small_work/<timestamp>/`; the generated
latest report is `result/<target_profile>/cpu/small_work.md`.

### Performance-issue workloads (`cpu/perf_issues`, `gpu/perf_issues`)

Every open tenferro-rs performance issue gets its workload added as cases when
the issue is opened, with the issue number recorded next to each case
(`issues` in `data/instances/perf_issues.json` /
`data/instances/gpu_perf_issues.json`, or the suite description / instance
`intent` where an existing suite already covers it). A performance-fix PR
reports numbers from those cases. There is no automated audit, gate or
scheduled run. Each family carries its reference arm(s) (faer direct, host
sgemm, PyTorch, cudarc memcpy, the eager or batched counterpart, ...);
`reference_for` names the compared case. Cases are built only from public
tenferro-rs APIs (`CpuEngine` with a caller-owned `Pool`, a reused eager
session, and public concrete/eager/prepared operations). Steady-state rows,
per-call session-entry diagnostics, eager AD workflows, counter runs, GPU
allocation-state diagnostics and the GPU first-call diagnostic are reported in
separate sections.

Edit `scripts/generate_perf_issue_cases.py` (it also writes the #1865/#1863
`cpu/einsum` instances), rerun it and bump the manifest version. Collection:

```bash
devcontainer exec --workspace-folder . bash -lc '
  BENCHMARK_TARGET_PROFILE=amd-cpu ./scripts/run_perf_issues.sh 1 4'
devcontainer exec --workspace-folder . --config .devcontainer/cuda/devcontainer.json \
  bash -lc 'BENCHMARK_TARGET_PROFILE=nvidia-gpu ./scripts/run_gpu_perf_issues.sh'
```

`BENCH_COVERAGE=full` adds the diagnostics, `BENCH_EFFORT=scan` is a
low-repetition screen, `BENCH_INSTANCE` filters case IDs and
`PERF_ISSUES_CORRECTNESS_ONLY=1` executes and validates every case without
timing. Raw runs go to `data/results/<target_profile>/{cpu,gpu}/perf_issues/<timestamp>/`.

For benchmark issues #247/#252/#253, first run the selected cases with
`PERF_ISSUES_CORRECTNESS_ONLY=1` on an A100 in the CUDA devcontainer, then
repeat the same selection without that flag, sequentially. Set `BENCH_INSTANCE`
to the comma-separated literal case IDs (including references) from
`data/instances/gpu_perf_issues.json` whose `kind` is `linalg_readback_latency`,
`prepared_decode` or `standard_batched_matmul`.
These are latency rows. The runner rebuilds the binary and records
`GPU_BENCH_CLOCK_RAMP_MS` (default 300); fixture preparation, compilation,
validation and output readback are outside the operation timer. Reports remain
under `result/nvidia-gpu/gpu/perf_issues.md`.

| tenferro-rs issue | Cases | Suite |
|---|---|---|
| #1897, #1899, #1904 | generic einsum cases (`*_abcd-dbef-acef_d4`, `*_ax-asb-xsb_d4s2`, `*_ij-jk-ik_m95k95n1`) | `cpu/small_work` |
| #2000, #1884 | `batched_lu_factor` / `batched_lu_solve` 1024x{8,16}, `cpu/linalg_batch_families` | `cpu/public_api` |
| #1803 B/C | `batched_solve`, `*_backward` rows | `cpu/cpu_ops` |
| #2186 | prepared-trace `grad_sum_{qr,eigh,lu}_{jvp,vjp}`, `grad_sum_{svd_s,solve}_{jvp,vjp,backward}`, `grad_sum_matmul_backward`, `grad_sum_batched_{matmul,solve}_backward` rows (1/4-thread runs) | `cpu/cpu_ops` |
| #1865 | `bin_omeinsum_{matmul_10x10,batched_matmul_8x8_batch_4,high_d_12x12_contract_4_batch_4}` | `cpu/einsum` |
| #1863 | `bin_permuted_r4_abcd_dbef_acef_d32` (1/4(/8)-thread runs) | `cpu/einsum` |
| #1992, #2003, #1995 | `decode_proj_f32_*`, `decode_block_copy_volume_f32_d1024_len8` | `cpu/perf_issues` |
| #1900 | `gemm_{c64,f64}_mm256_t1` | `cpu/perf_issues` |
| #1615 | `conj_dot_{f64,c64}_*` | `cpu/perf_issues` |
| #2007 | `small_solve_f64_*` | `cpu/perf_issues` |
| #1803 A | `eager_backward_matmul2x2_f64_leaves*` | `cpu/perf_issues` |
| #1990 | `tanh_chain_f32_*` | `cpu/perf_issues` |
| #2006 (+ #2010 PR-B1 single call) | `{layer_norm,rms_norm}_f32_*` | `cpu/perf_issues` |
| #1975 (#2010 PR-B1) | `activation_{erf,sigmoid,silu,softplus,gelu,gelu_tanh}_f32_*` | `cpu/perf_issues` |
| #1976 (#2010 PR-B1) | `{softmax,log_softmax,masked_softmax}_f32_*`, `reduce_mean_f32_*` | `cpu/perf_issues` |
| #2008 (#2010 PR-B1) | `take_along_axis_rows_f64_*` | `cpu/perf_issues` |
| #1885 §4.1 | `small_contraction_abcd-dbef-acef_f64_*_d4` | `cpu/perf_issues` |
| #2180 | `metadata_transpose_view_f64_rank8_t*` and Julia metadata reference | `cpu/perf_issues` |
| #2197 | `prepared_dot_general_f32_decode_len8*` (prepared, eager, PyTorch) | `gpu/perf_issues` |
| #2193 | `standard_batched_matmul_f64_b16_32_cublas*` (trailing-batch fast path, batch-outer fallback, PyTorch) | `gpu/perf_issues` |
| #2192, #2204, #2195 | `{solve,qr}_readback_latency_f64_n*` and PyTorch references | `gpu/perf_issues` |
| #2009 | `transfer_{up,down}_f64_*` (the cudarc arms are an output-reuse lower bound: they reuse one destination while the tenferro arms allocate) | `gpu/perf_issues` |
| #1887 | `alloc_zero_f64_*` | `gpu/perf_issues` |
| #1885 §3.1-§3.4 | `small_blocks_gemm_*`, `batched_{qr,svd}_*`, `qr_live_buffers_*`, `first_call_transpose_*` | `gpu/perf_issues` |
| #2078 | `raw_scope_entry_f64_{empty-idle,empty-behind-queued-gemm,sync-behind-queued-gemm}` | `gpu/perf_issues` |
| #2079 | `eager_op_f32_{add,dot_general}_decode_*` | `gpu/perf_issues` |
| #2080 | `gather_embedding_f32_vocab{8192,65536,248320}_*` | `gpu/perf_issues` |
| #2081 | `pool_retention_f64_*` (allocation-state diagnostic) | `gpu/perf_issues` |
| #2082 | `reshape_constant_f32_64M_{constant,op-output}` | `gpu/perf_issues` |
| #2083 | `vendor_handle_cublas_f64_{create-destroy,reused}` | `gpu/perf_issues` |
| #1924 | `vendor_churn_f64_cycles{8,64}` (state diagnostic: process RSS per cycle, the leak the issue documents, plus device free bytes) | `gpu/perf_issues` |
| #1839, #1849 | `svd_driver_c64_n{64,256,1024}_{auto,gesvdj,gesvd,xgesvdp}` | `gpu/perf_issues` |
| #1846, #1852, #1923 | `eigh_batched_{f64,c64}_n{16,32,128}_{auto,syevd,syevj}` | `gpu/perf_issues` |
| #1898 | `hadamard_f32_1024x1024_{dot-general,multiply}` | `gpu/perf_issues` |
| #1873, #1805 | `contraction_plan_churn_f64_{distinct-plans,repeated-plan}` | `gpu/perf_issues` |
| #1949 | `dot_general_destination_f64_{owned-dst,borrowed-dst}` | `gpu/perf_issues` |
| #1925 | `borrowed_input_gemm_f64_n{8,32}_{owned-input,view-input}` | `gpu/perf_issues` |
| #2192 | `dense_solve_f64_512_rhs16` | `gpu/dense` |
| #2178 | `typed_elemwise_f64_add_{bcast,permuted_view}_counter`, `permute_materialize_f64_r4_counter`, `fused_elemwise_f64_serial_counter`, `reduce_axis_f64_counter` (allocation counters, 1/2 threads, host-loop references) | `cpu/perf_issues`, trend in `cpu/overhead_smoke` |

### Overhead smoke (`cpu/overhead_smoke`)

A small nightly trend view for the allocation-free provider work of
tenferro-rs #2178 (tenferro-benchmark #197): ten small public calls (stride-0
and permuted-view add, rank-4 transpose, traced fused `a*b+c` at backend
thread budgets 1 and 2, axis reduction, concatenate, prepared einsum at n=2/4)
on one run thread. Eight rows measure steady-state operations in entered
sessions; two separately named `run_prepared` diagnostics include runtime-internal
session entry/exit and are reported in a separate table. Each row reports ns/op
and allocs/op. Allocation counts come from the pooled steady state of the matching
`cpu/perf_issues` counter case; compare matching fixtures, thread budgets and
execution scopes across nights.
Nothing gates here (the gates live in each repository's PR CI).
`scripts/run_all.sh` runs it once after the other suites
(`RUN_OVERHEAD_SMOKE_SUITE=0` skips it); standalone:

```bash
devcontainer exec --workspace-folder . bash -lc '
  BENCHMARK_TARGET_PROFILE=amd-cpu ./scripts/run_overhead_smoke.sh'
BENCHMARK_TARGET_PROFILE=mac-cpu ./scripts/run_overhead_smoke.sh
```

Edit `scripts/generate_overhead_smoke_cases.py` and rerun it to change the
rows. Raw runs go to `data/results/<target_profile>/cpu/overhead_smoke/<timestamp>/`;
the latest report is `result/<target_profile>/cpu/overhead_smoke.md`.

### LibTorch C++ reference (`cpu/libtorch_reference`)

An ad-hoc same-host ratio for tenferro-rs#2769: `dot_general_read_into` vs
`at::mm_out`, `add` vs `at::add`, `scale_real` vs `at::mul(a, 2.0)`, and
`reduce_sum(None)` vs `at::sum`, one thread and n = 2, 4, 8, 16 f64. It exists
to separate C++ ATen dispatch from the Python loop used by the published
suites. The runner records governor/boost and writes raw samples and a ratio
report under `data/results/libtorch-cpp-reference/`; nothing is ingested and
no row gates. Build and run instructions, including the CMake torch-free
default, are in [docs/libtorch-reference-arm.md](docs/libtorch-reference-arm.md).

### CPU permutation suite (`cpu/permutation`)

A standalone materialize/copy-kernel benchmark comparing tenferro-rs
`to_contiguous` against strided-rs, HPTT, Julia Base, and Strided.jl. An
internal untimed odometer implementation provides the correctness reference.
Every timed call includes fresh destination allocation for a common
end-to-end materialization comparison. Spec:
[docs/permutation-suite.md](docs/permutation-suite.md).

```bash
uv sync
./scripts/setup_extern_deps.sh
# Multiple thread counts are measured sequentially in one run.
# Without PERMUTATION_EXTRA_FEATURES=hptt the HPTT column is omitted (`-`);
# without `julia` on PATH the Julia columns are omitted. Tracked latest
# reports include both.
PERMUTATION_EXTRA_FEATURES=hptt \
BENCHMARK_TARGET_PROFILE=mac-cpu ./scripts/run_permutation.sh 1 4
```

For a quick trial run, the suite honors `PATTERN_ID` (restrict to one
pattern), `BENCH_RUNS`, and `BENCH_WARMUPS`:

```bash
BENCHMARK_TARGET_PROFILE=mac-cpu \
PATTERN_ID=transpose_2d_2048 \
BENCH_RUNS=1 \
BENCH_WARMUPS=0 \
  ./scripts/run_permutation.sh 1
```

This writes `result/<target_profile>/cpu/permutation.md`. Pattern definitions
live in `data/instances/permutation_patterns.json` and are read by both the
Rust and Julia runners; result records are validated against
`schemas/permutation-result.schema.json`. The suite is also included by
`./scripts/run_all.sh 1 4` unless `RUN_PERMUTATION_SUITE=0` is set.

### GPU suites (CUDA devcontainer)

The CUDA devcontainer keeps its Python environment in a container-only named
volume mounted over `.venv`, so a host or CPU-devcontainer `uv sync` cannot
replace its CUDA PyTorch/JAX wheels (see
[docs/gpu-devcontainer.md](docs/gpu-devcontainer.md)). If the GPU runners skip
`pytorch-cuda` / `jax-cuda` (they exit 0 and the report is missing those
columns) rather than failing, the container's CUDA backends are missing or do
not see the GPU. Reinstall them inside the container and verify:

```bash
devcontainer up --workspace-folder . --config .devcontainer/cuda/devcontainer.json

# Reinstall the CUDA wheels (postCreateCommand does exactly these three steps):
devcontainer exec --workspace-folder . --config .devcontainer/cuda/devcontainer.json \
  bash -lc '
    (uv sync --frozen || uv sync)
    uv pip install "torch>=2.12.0" --extra-index-url https://download.pytorch.org/whl/cu126
    uv pip install "jax[cuda12]"
    uv run python -c "import torch, jax; assert torch.cuda.is_available(); jax.devices(\"cuda\"); print(\"CUDA OK:\", torch.__version__)"'
```

The container brings no tenferro-rs checkout, and `postCreateCommand` does not
create one. Run the setup script once per workspace before the first GPU run
(and initialize the submodule for the tensor-network suite):

```bash
devcontainer exec --workspace-folder . --config .devcontainer/cuda/devcontainer.json \
  bash -lc '
    ./scripts/setup_extern_deps.sh
    git submodule update --init extern/TensorNetworkBenchmarks'
```

Without `extern/tenferro-rs`, `scripts/run_gpu_suite.sh` cannot build its Rust
arm (every `tenferro-*` dependency is a path into the checkout), and its
per-suite metadata step fails with
`tenferro dir does not exist: .../extern/tenferro-rs`
(`scripts/collect_run_metadata.py`), which marks the run as failed validation.

A GPU node with a CUDA module and driver can also collect without a container;
see "Host (non-container) runs" in that document for the required variables,
offline preparation and a PBS example. The recorded `environment.container` and
toolkit/vendor versions in the report say which kind of run it was.

If `nvidia-smi` fails inside a previously created container ("Failed to
initialize NVML" / `CUDA_ERROR_NO_DEVICE`) while the host GPU is fine,
`docker restart <container>` usually restores GPU access — no rebuild needed.

The routine set is dense, einsum, sparse, tensor-network, elementwise, both
linalg AD suites, permutation and the seven public-API families;
`docs/gpu-routine-coverage.md` lists every case, the driver and the row cost.

```bash
devcontainer exec --workspace-folder . --config .devcontainer/cuda/devcontainer.json \
  bash -lc 'BENCHMARK_TARGET_PROFILE=nvidia-gpu ./scripts/run_gpu_suite.sh'

# One suite alone (a probe, not a routine refresh):
devcontainer exec --workspace-folder . --config .devcontainer/cuda/devcontainer.json \
  bash -lc 'BENCHMARK_TARGET_PROFILE=nvidia-gpu GPU_BENCH_SUITE=benchmarks/gpu/linalg_jvp_vjp.yaml ./scripts/run_gpu_suite.sh'

# gpu/permutation (standalone, like cpu/permutation):
devcontainer exec --workspace-folder . --config .devcontainer/cuda/devcontainer.json \
  bash -lc 'BENCHMARK_TARGET_PROFILE=nvidia-gpu ./scripts/run_gpu_permutation.sh'
```

`gpu/permutation` honors the same quick-trial variables as the CPU suite
(`PATTERN_ID`, `BENCH_RUNS`, `BENCH_WARMUPS`), plus `GPU_BENCH_DEVICE` for
the CUDA ordinal:

```bash
devcontainer exec --workspace-folder . --config .devcontainer/cuda/devcontainer.json \
  bash -lc 'BENCHMARK_TARGET_PROFILE=nvidia-gpu \
    PATTERN_ID=transpose_2d_2048 BENCH_RUNS=1 BENCH_WARMUPS=0 \
    ./scripts/run_gpu_permutation.sh'
```

After any GPU run, **check the generated report for the full backend set**
(the [Comparison Backends](#comparison-backends) section lists what each
suite compares; for `gpu/permutation` that is two tenferro columns, cuTENSOR,
PyTorch CUDA, JAX CUDA, and memcpy-d2d). A column that is `-` on every row
means that backend's runner skipped — usually missing CUDA wheels in the container, above.
Like `run_all.sh`, these scripts **overwrite** the tracked latest reports
under `result/nvidia-gpu/`; after a trial or partial run, restore them before
committing (`git checkout -- result/`).

The GPU tensor network benchmark uses problem data from
[`extern/TensorNetworkBenchmarks/`](extern/TensorNetworkBenchmarks/), based on
the upstream [TensorNetworkBenchmarks](https://github.com/TensorBFS/TensorNetworkBenchmarks)
repository; see [docs/tensornetwork-gpu.md](docs/tensornetwork-gpu.md).

## Measurement Policy

- Benchmarks are always run **sequentially** — never multiple benchmark
  processes at once, including different thread-count variants of the same
  suite (see [AGENTS.md](AGENTS.md)).
- Thread counts are controlled via `RAYON_NUM_THREADS` / `OMP_NUM_THREADS` /
  `JULIA_NUM_THREADS`. CPU pinning is unavailable on macOS; on Linux the
  devcontainer convention applies no `taskset`/`numactl` pinning either. The
  effective thread environment is recorded in each run's `run.yaml`.
- Every run records provenance (target profile, suite, tenferro-rs commit,
  CPU/GPU info) in `data/results/.../run.yaml`.
- A provider's thread count does not prove which CPUs its threads may use:
  BLAS/LAPACK provider threads inherit the CPU mask of the thread that creates
  them. At least one run per lane records the observed per-thread
  `Cpus_allowed_list` groups with
  [`scripts/cpu_provider_affinity_check.py`](scripts/cpu_provider_affinity_check.py)
  (`--output FILE.json -- COMMAND`), which also reports whether the run was
  signalled. A 4-thread provider whose threads are all confined to one CPU is a
  configuration failure, not a result.

## Comparison Backends

CPU einsum reports compare `tenferro-trace`, `tenferro-eager`, `pytorch-cpu`,
`jax-cpu`, and `omeinsum-jl` (Julia; see [docs/einsum-suite.md](docs/einsum-suite.md#backends)).
GPU reports compare `tenferro-cuda-trace`,
`tenferro-cuda-eager`, `pytorch-cuda`, `jax-cuda`, and vendor-specific CUDA
backends where meaningful. The `cpu/permutation` suite has its own backend
set (tenferro-rs `to_contiguous`, HPTT, strided-rs, Julia Base, Strided.jl,
memcpy); `gpu/permutation` compares tenferro CUDA transpose paths
against cuTENSOR, PyTorch/JAX CUDA, and a device-to-device memcpy baseline.

The `cpu/public_api` suite additionally compares two Julia columns,
`julia-base` (natural Base/LinearAlgebra spellings, e.g. `permutedims!`,
`cholesky`, `eigen`, `gather`/`slice` indexing, `reshape`/`transpose`/`@view`
metadata-only views, broadcast-into/`mul!`/`copyto!` output reuse, and
complex Base/LinearAlgebra spellings) and `strided-jl` (natural
[Strided.jl](https://github.com/Jutho/Strided.jl) `@strided` fused-broadcast
spellings), populated only where each spelling naturally applies:
`strided-jl` covers the elementwise/chain/transpose rows, the elementwise
`cpu/output_reuse` `_into` rows, and the elementwise `cpu/complex` rows
(conj/mul/div/exp/log); reductions and dense linalg have no natural
Strided.jl spelling, so those stay `julia-base`-only. `julia-base` also now
covers `cpu/indexing_layout`, `cpu/view_metadata`, `cpu/output_reuse`, and
`cpu/complex`, with a few rows left missing where Julia Base has no natural
spelling: `pad` (edge padding), `broadcast_in_dim_view` (a zero-stride
broadcast array view), and `extract_diagonal` (batched diagonal extraction).
Julia is column-major like tenferro-rs, so these columns need no
PyTorch/JAX-style layout reconstruction to preserve the same logical fixture
values. **Attribution**: Strided.jl is prior art for tenferro-rs' strided-rs
kernel layer (both implement strided-array views and fused, cache-blocked
elementwise/permutation kernels); the `strided-jl` column exists to make that
lineage visible in the comparison, not merely to add another backend.

PyTorch Python is the ATen comparison backend of the published target-profile
suites. The only C++ Torch/LibTorch runner is the ad-hoc
`cpu/libtorch_reference` same-host ratio for tenferro-rs#2769 (see
[docs/libtorch-reference-arm.md](docs/libtorch-reference-arm.md)); it is not
ingested into a target profile and does not gate. The PyTorch CPU provider is
detected at run time and recorded in `run.yaml` and generated reports.

### CPU provider pairs

tenferro-rs 0.12 has one CPU backend: its own faer-based kernels and thread
pool (tenferro-rs #2608). There is no provider to select, link or record, so a
CPU row compares one implementation against two reference frameworks:

| Side | Selection | Linux |
|---|---|---|
| tenferro | none (single backend) | faer kernels, harness-built |
| PyTorch CPU | build-time choice inside the wheel | wheel-bundled Intel MKL |
| JAX CPU | XLA CPU | XLA's own kernels; dot reported separately |

Consequences to state in a report instead of assuming provider identity:

- A CPU lane is **tenferro(faer) vs PyTorch(bundled MKL)**, not one BLAS on both
  sides. That is the comparison upstream intends; the vendor-versus-colmat
  comparison lives in colmat-benchmark.
- Pages committed before the migration carry `blas: mkl | openblas |
  accelerate`. They are history: the harness can no longer link those
  providers, so do not read them as provider-matched against new runs and do
  not present their differences as implementation speedups.
- Record the reference's own provider report (`torch.__config__` BLAS/MKL/OpenMP
  lines, JAX's provider and dot backend) with `run.yaml`, so a reader can see
  what each side actually executed.

## Documentation

- [macOS CPU workflow](docs/macos-cpu.md): native run, no Docker.
- [Linux CPU devcontainer workflow](docs/linux-devcontainer.md):
  Docker/devcontainer and the recorded PyTorch provider.
- [NVIDIA GPU devcontainer workflow](docs/gpu-devcontainer.md): CUDA
  devcontainer.
- [Einsum suite and instance selection](docs/einsum-suite.md): source
  benchmark, selection rules, diagnostic cases, path strategies.
- [CPU permutation suite](docs/permutation-suite.md): materialize-kernel
  benchmark spec (patterns, backends, fair-comparison guards).
- [GPU permutation suite](docs/gpu-permutation-suite.md): CUDA port of the
  permutation suite.
- [GPU tensor network suite](docs/tensornetwork-gpu.md):
  TensorNetworkBenchmarks parity on CUDA.
- [Result layout and metadata](docs/results.md): `target_profile`,
  `suite_id`, `run.yaml`, latest reports.
- [Architecture terminology](docs/architecture.md): suite, runner, backend,
  strategy, target profile.
- [LibTorch C++ reference arm](docs/libtorch-reference-arm.md): the ad-hoc
  same-host ratio for tenferro-rs#2769.
- [PyTorch einsum dispatch notes](docs/pytorch-einsum-dispatch.md): PyTorch
  source investigation notes.

## Development Checks

Run these after changing benchmark scripts or schemas:

```bash
uv run python scripts/validate_benchmark_suite.py benchmarks/cpu/einsum.yaml benchmarks/cpu/permutation.yaml
uv run python scripts/validate_benchmark_suite.py benchmarks/gpu/dense.yaml benchmarks/gpu/einsum.yaml benchmarks/gpu/sparse.yaml benchmarks/gpu/tensornetwork.yaml
bash tests/test_suite_result_layout.sh
bash tests/test_run_all_docs_outputs.sh
bash tests/test_clean_extern_deps.sh
bash tests/test_setup_extern_tenferro_checkout.sh
bash tests/test_permutation_result_schema.sh
cmake -S cpp -B build/cpp-plan-test
cmake --build build/cpp-plan-test --target einsum_plan_test
ctest --test-dir build/cpp-plan-test --output-on-failure
```

## License

MIT
