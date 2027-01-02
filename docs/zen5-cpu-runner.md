# CPU measurement runner (`evo2-zen5-16c` via Slurm)

The maintained CPU profile is **`evo2-zen5-16c`** (AMD Ryzen AI MAX+ 395 via
Slurm; documented below). **`ryzen-9955hx-cpu`** ([Ryzen 9 9955HX](9955hx-cpu.md))
is kept as an optional manual reference profile, and `zen5-cpu` (HX 470) remains
historical. The legacy self-hosted HX 470 workflow
(`benchmark-weekly-zen5-cpu.yml`) has been retired and removed.

## Collecting on evo2 via Slurm (`evo2-zen5-16c`)

`evo2` (AMD Ryzen AI MAX+ 395, 16 physical cores; owner-configured for
measurement with SMT off, boost off, and a 3.0 GHz `scaling_max_freq` cap,
profile `evo2-zen5-16c`) is the maintained **Slurm-only measurement host**
(single node, whole-node exclusive shape 16 CPU / 29000 MB, partitions `bench`
for the default long cells with no time cap and `perf` for cells at most 30
minutes, cgroup CPU allocation over CPUs 0–15).
Do **not** install a GitHub Actions runner, worker slot, or any resident
process on `evo2`, and do **not** build outside a Slurm allocation: checkout
sync and Cargo/Python/Julia builds happen inside the job before the idle gate
and before any timing starts.

**Operator gates (not enforced by repo scripts):** Slurm must be installed and
healthy on `evo2`, and the campaign r3 six-cell verification gate on `evo2`
must be satisfied as an operator gate before treating `evo2-zen5-16c` numbers
as a baseline — the repo scripts verify host CPU model, power state, idle
allocation, and partition time limits, not the external r3 campaign gate.

### Per cell (default)

The weekly set is split into *cells*, one Slurm job each: a cell is one suite
with its thread counts, as `scripts/evo2/run.sbatch --list-cells` prints it
(`cpu/einsum` in the 1T, 4T and 8T rows, then `fft`, `small_work`,
`session_matrix`, `overhead_smoke`, `public_api`, `perf_issues`, `latency`).
The `latency` cell runs `cpu/latency` at 1T and 8T and records its raw run under
`~/work/tenferro-latency/data/results/evo2-zen5-16c/cpu/latency/<job>` on the
compute host so it never lands in a worker slot. Each cell
carries a declared budget in minutes, and that budget decides its partition: at
most `EVO2_PERF_MAX_MINUTES` (30) goes to `perf`, anything longer to `bench`.
The 30-minute limit is enforced, not just respected: a cell whose budget does
not fit is refused rather than submitted to `perf`, both by
`submit_cells.sh` and by the worker itself (`--cell` fails when
`SLURM_JOB_PARTITION=perf` and the cell declares more than 30 minutes). The
worker also fails a `perf` allocation whose `SLURM_JOB_TIME_LIMIT` is above 30
minutes, so a hand-written `sbatch --partition=perf --time=02:00:00` cannot get
around the declared budget.

Each cell job resolves its own placement: it reads `Cpus_allowed_list` from its
own cgroup, runs the idle gate over those CPUs, and only then exports
`PINNED_PLACEMENT=allocated` (the driver never passes or guesses it). Each
runner then re-checks the cgroup through `scripts/cpu_pinning.sh`, which refuses
an `allocated` placement that is narrower than the whole node. The job verifies
`boost=0`, `scaling_max_freq=3000000` and `scaling_governor=performance` before
and after collection, and exits non-zero without recording a run list when any
check fails or the allocation is busy.

The declared budget is collection time. The first cell submitted into a run dir
that has no cell recorded yet also pays the cold in-allocation build
(`setup_extern_deps`, `cargo build --release`, `uv sync`, julia instantiate);
`submit_cells.sh` adds `EVO2_BUILD_ALLOWANCE_MINUTES` (default 20) to that
cell's time limit and, when the total no longer fits the 30-minute `perf`
ceiling, sends that first cell to `bench` to warm the build. Later cells reuse
the incremental build, which the remaining margin covers (at most 10 minutes;
the `perf` cap can reduce it, as it does for `fft` at 25 + 10 > 30). The default table
starts with `cpu/einsum` at 1T, so the default run pays the cold build on
`bench`; a subset that starts with a `perf` cell is paid for the same way.

A worker on `evo` (the submitting host) runs the three steps in order; the
jobs run on the selected bench host over ssh (`BatchMode=yes`, `ConnectTimeout=10`),
so nothing stays resident there. Bench host settings (SSH route, expected
hostname, and work root) come from `campaign_toolkit/hosts.yaml` (default
`evo2`, with `--host <name>` and `--ssh-route <route>` supported by
`submit_cells.sh`, `wait_cells.sh`, `aggregate_cells.sh`, and
`submit_perf_cells.sh`). All four drivers resolve the default `evo2` host and
use SSH by default; `--local`, or `EVO2_SSH=""` (with no explicit
`--host`/`--ssh-route`) for the default `evo2` target, selects local execution,
where the local hostname is still checked against the resolved host's expected
hostname. A host other than `evo2` keeps SSH unless `--local` is given.
`EVO2_SSH` overrides `evo2`'s SSH route: an
unregistered alias resolves to `evo2` (and checks `EVO-X2`), while a value
matching another table host's name or alias selects that host. Targeting
another host through an unregistered alias requires `--host <name>
--ssh-route <alias>` (or that host's `ssh_route_env`, e.g. `EVO3_SSH` with
`--host evo3`); an unregistered `--ssh-route` requires `--host <name>`. Weekly
runs stay on `evo2` (the default job prefix `tenferro-evo2-` does not move
with `--host`), and before/after comparisons
(`scripts/detect_regressions.py` and `campaign-toolkit`'s `compare_runs`) refuse
runs recorded on different hosts:

```bash
export EVO2_REPO_DIR=/home/shinaoka/work/tenferro-evo2-0.12/tenferro-benchmark
export EVO2_REMOTE_WORKER="$EVO2_REPO_DIR/scripts/evo2/run.sbatch"
export EVO2_REMOTE_RUN_DIR=/home/shinaoka/work/tenferro-evo2-0.12/run-<UTC>
scripts/evo2/submit_cells.sh --host evo2 --run-dir /tmp/evo2-run-<UTC>  # submit; prints the run dir
scripts/evo2/wait_cells.sh --host evo2 /tmp/evo2-run-<UTC>              # wait; one line per cell
scripts/evo2/aggregate_cells.sh --host evo2 /tmp/evo2-run-<UTC>         # fetch remote runs and render pages once
```

The driver reads the cell table from the local `EVO2_WORKER` and submits
`EVO2_REMOTE_WORKER` (default: the same path). Set `EVO2_REMOTE_WORKER` and
`EVO2_REPO_DIR` when the checkout is not at the same path on both hosts, and
`EVO2_REMOTE_RUN_DIR` when the submitting host and compute node do not share a
filesystem (keeping raw measurement data under `/home/shinaoka/work/` on `evo2`
rather than on the submitting slot). In remote mode (the default, or when
`EVO2_SSH` is set), `submit_cells.sh` runs a remote pre-flight
(`command -v sbatch`) before submitting any cell, and `aggregate_cells.sh`
reads `cells/<cell>.runs` from `EVO2_REMOTE_RUN_DIR` over SSH, copies each
recorded `data/results/...` directory into the local checkout, and publishes
once from those local paths. In local mode (`--local` or `EVO2_SSH=""` with no
explicit `--ssh-route`), `aggregate_cells.sh` enforces that every run directory
listed in `cells/<cell>.runs` exists inside the local checkout (shared-path
requirement).
`EVO2_WORKER`, `EVO2_REMOTE_WORKER` and `EVO2_JOB_PREFIX`
are also what makes the driver runner-independent: a zen5 batch file that
prints the same five-column `--list-cells` table uses the same driver,
manifest and skip logic, with no evo2-specific branch in the driver.

`submit_cells.sh` submits one `sbatch --parsable` per cell (`--exclusive`,
`--nodes=1 --ntasks=1 --cpus-per-task=16 --mem=29000M`, `--chdir=<repo>`, the
worker as `--cell <id>`), into a run dir `$HOME/evo2-runs/<UTC timestamp>`
unless `--run-dir` is given. The driver passes `EVO2_RUN_DIR` (using
`EVO2_REMOTE_RUN_DIR` when set) and `EVO2_REPO_DIR`, so the job uses this
checkout even when the driver runs from another directory. It writes
`manifest.tsv` (cell, job id, partition, time limit, budget) and `cells.tsv`
(the table the run used) and validates every cell (and remote `sbatch`
availability in remote mode) before submitting anything, so a bad table
or missing `sbatch` never leaves a half-submitted run behind. Re-running it on
the same run dir submits only the cells the manifest does not list yet.
`--list` shows the effective partition and time limit per cell without
submitting, including the first cell's cold-build allowance and any relocation
from `perf` to `bench` on a fresh run; `--dry-run` prints the `sbatch`
commands, and `--cells a,b` submits a subset.

`evo2` does not install `sacct`, so `wait_cells.sh` polls `squeue -h -j <ids>
-o %i,%T,%M` for active jobs, inspects finished jobs with `scontrol show job -o
<id>` (retained 24 hours after completion), and falls back to
`/var/log/slurm/jobcomp.log` (`EVO2_JOBCOMP_LOG`) when a job has aged out of
`scontrol`. It prints one line per cell in manifest order
(`cell=… job=… state=… exit=… elapsed=… result=ok|fail|pending`) and exits
non-zero when any cell failed or timed out; re-running it prints the same
table and the same verdict, so it is safe to call again after a disconnect. A
pending job that disappears from `squeue`, `scontrol`, and `jobcomp.log` (or
never appears) is failed after `EVO2_WAIT_MAX_MISSES` consecutive poll(s)
(default 3) instead of waiting forever, while transport or Slurm query errors
fail closed (exit 2). `--once` polls once, `--timeout SECONDS` bounds the wait,
`--interval` sets the poll period.

Each cell job records the run directories it produced in
`<run-dir>/cells/<cell>.runs` instead of publishing: a page is the rendering of
all the selected runs of a suite at once, so publishing from a single cell would
replace the page with that cell's thread rows only. A cell is therefore raw-only
by default (`BENCHMARK_RAW_ONLY` defaults to 1 for `--cell`; override with
`BENCHMARK_RAW_ONLY=0` only when a cell really is the whole suite), and
`aggregate_cells.sh` renders once from every cell's runs via
`scripts/publish_suite_runs.py`. It refuses to publish while a cell has no run
list, unless `--allow-partial` is given.

A failed or timed-out cell is re-submitted on its own with `--force --cells
<id>` into the same run dir: the other cells are already recorded there and are
skipped, while the named cell ignores its manifest row, has its stale
`cells/<id>.runs` deleted, and gets its manifest row replaced after the new
`sbatch` succeeds. A plain `--cells <id>` is still a no-op for a cell already in
the manifest.

### One job for the whole suite (fallback)

The single-job shape is still available: it is the right choice for a one-off
full sweep and it is what the commands below assume when nothing is said about
cells.

A worker on `evo` submits the batch job and waits for completion with two
commands:

```bash
job_id=$(ssh -o BatchMode=yes -o ConnectTimeout=10 evo2 "sbatch --parsable --chdir=<evo2-repo-path> scripts/evo2/run.sbatch")
ssh -o BatchMode=yes -o ConnectTimeout=10 evo2 "until scontrol show job -o ${job_id} | grep -Eq 'JobState=(COMPLETED|FAILED|CANCELLED|TIMEOUT|OUT_OF_MEMORY|NODE_FAIL)'; do sleep 60; done; scontrol show job -o ${job_id}"
```

`scripts/evo2/run.sbatch` refuses to run outside Slurm, checks the CPU model
(`Ryzen AI MAX+ 395`), verifies `cpufreq/boost=0`,
`scaling_max_freq=3000000`, and `scaling_governor=performance` (before and
after collection), builds `extern/tenferro-rs` at the harness build pin
(`pins/tenferro-rs-build.rev`, falling back to `pins/tenferro-rs.rev`)
inside the allocation, runs a `pinned.sh`-equivalent idle check across the
allocated CPUs (exiting 75 if busy; `BENCHMARK_ALLOW_BUSY_HOST=1` is refused),
and records the zen5 CPU suite set with `PINNED_PLACEMENT=allocated`:

| command | suites |
| --- | --- |
| `run_all.sh 1 4 8` | `cpu/einsum`, `cpu/cpu_ops`, `cpu/linalg_jvp_vjp` per thread count |
| `run_cpu_fft.sh 1 4` | `cpu/fft` (1T/4T, the same rows as the per-cell `fft` cell) |
| `run_small_work.sh 1 4 8` | `cpu/small_work` |
| `run_cpu_session.sh 1 4 8` | `cpu/session_matrix` |
| `run_overhead_smoke.sh` | `cpu/overhead_smoke` |
| `run_cpu_public_api.sh 4 8` | `cpu/public_api` |
| `run_perf_issues.sh 1 4 8` | `cpu/perf_issues` (a recorded failed case is published; an unfinalized run fails the job) |
| `run_cpu_latency.sh 1 8` | `cpu/latency` (LibTorch C++ reference arm; raw run under `~/work/tenferro-latency/...` on the compute host) |

The sbatch spells out those calls (rather than relying on `run_all.sh`'s
follow-up defaults) and passes `RUN_FFT_SUITE=0 RUN_PUBLIC_API_SUITE=0
RUN_PERMUTATION_SUITE=0 RUN_PERF_ISSUES_SUITE=0 RUN_SMALL_WORK_SUITE=0
RUN_OVERHEAD_SMOKE_SUITE=0` to `run_all.sh`, because `run_all.sh`'s defaults
differ between its single- and multi-thread-count paths and a default change
must not silently add or drop a suite or a thread row. `cpu/permutation` runs
only when `RUN_PERMUTATION_SUITE=1` is exported in the submit environment
(Slurm propagates it). The fallback `#SBATCH --time=12:00:00` walltime covers
the full suite set, the in-allocation builds above, and post-collection
rendering. Both this fallback and the per-cell path run `cpu/fft` at 1T/4T
(whereas the historical `zen5-cpu` profile recorded 1T/4T/8T). A cell submitted by `submit_cells.sh`
gets its own `--time` instead (declared budget plus 10 minutes, plus the
first-cell build allowance described above, capped at 30 on `perf`). Pass a mode
argument (`main`, `public_api`, `perf_issues`, `latency`, `fft`,
`session_matrix`, `small_work`, `overhead_smoke`, `permutation`) to run one
part instead of `all`: `main` is the `run_all.sh` row above plus `cpu/latency`
(1T/8T), without `public_api` and `perf_issues`. Splitting a run across modes is the way to stay inside the 12 h
when a build is slow or a suite has to be repeated.

Under `PINNED_PLACEMENT=allocated` the 1T/4T/8T rows are *not* narrowed to
their declared masks (no per-row `srun --exact` is used): only the thread budget
is, and `measured_cpus` is the whole allocation. The sbatch also fails the job
after collection when an `cpu/einsum` run has no `julia_omeinsum_t*.log` arm.

## Why evo2 Slurm for canonical results, and how the hosted nightlies are published

Canonical CPU regression tracking runs on `evo2` (`evo2-zen5-16c`) via Slurm rather than on
the GitHub-hosted nightlies:

- The nightlies (`benchmark-nightly-linux-cpu.yml` -> `amd-cpu`,
  `benchmark-nightly-mac-cpu.yml` -> `mac-cpu`) run on GitHub-hosted runners with
  `BENCHMARK_ALLOW_BUSY_HOST=1`, no pinned rows, `PUBLICATION_GATE_PROFILE=quick`, and a VM
  whose CPU model is not fixed; their own workflows call the results "reference-quality
  indicators only". `amd-cpu` no longer names the EPYC 7713P it was created for.
- `regenerate_report_summaries.py --check` re-derives each `maintained` page from tracked run
  directories; `amd-cpu` / `mac-cpu` runs are local-only (`.gitignore`) and ingested through
  `ingest-results.yml` with provenance receipts instead.
- On GitHub Pages (`publish-results.yml`), the canonical CPU page (`cpu/index.html`), trend
  charts, `history.html`, and the generated `README.md` table cover only the maintained
  dedicated profile (`evo2-zen5-16c`). The GitHub-hosted nightlies (`amd-cpu` and `mac-cpu`)
  are published in a **separate "GitHub-hosted runners (reference only)" section**
  with an explicit reference-only notice. Overview and latency overview pages are
  under `_site/hosted/<profile>/`; suite pages are under `_site/<profile>/cpu/`.
  These results stay separate from the canonical dedicated-hardware pages.

## Retirement of the HX 470 self-hosted runner (`benchmark-weekly-zen5-cpu.yml`)

The former `zen5-cpu` GitHub Actions self-hosted runner workflow on `evo` (AMD Ryzen AI 9
HX 470, label `zen5-cpu`) has been removed now that `evo2-zen5-16c` via Slurm is the
maintained CPU collection path. Do not re-add a persistent GitHub Actions self-hosted runner
for CPU benchmarks on `evo` or `evo2`; all pull-request workflows remain restricted to
GitHub-hosted runners (enforced by `scripts/ci/tests/test_zen5_weekly_workflow.py`). The
historical `zen5-cpu` records stay under `data/results/zen5-cpu/` and `result/zen5-cpu/`.
The anomalies in its 8T `public_api` `lstsq` row are recorded in
[public-api-lstsq-8t-527.md](public-api-lstsq-8t-527.md).
