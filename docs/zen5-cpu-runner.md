# The zen5-cpu self-hosted runner

The HX 470 reports are historical. The active CPU profile is collected
manually on the [Ryzen 9 9955HX](9955hx-cpu.md).
`benchmark-weekly-zen5-cpu.yml` remains a manual-dispatch workflow for
rerunning the historical HX 470 profile.

## Collecting on evo2 via Slurm (`evo2-zen5-16c`)

`evo2` (AMD Ryzen AI MAX+ 395, 16 physical / 32 logical threads, SMT2, profile
`evo2-zen5-16c`) is a **Slurm-only measurement host** (single node, partitions
`bench` for the long cells and `perf` for the ones under 30 minutes, one job
owns the entire machine exclusively, cgroup CPU allocation).
Do **not** install a GitHub Actions runner, worker slot, or any resident
process on `evo2`, and do **not** build outside a Slurm allocation: checkout
sync and Cargo/Python/Julia builds happen inside the job before the idle gate
and before any timing starts. Do not submit anything until Slurm is installed
on `evo2`; until then this directory is preparation and offline tests only.

### Per cell (default)

The weekly set is split into *cells*, one Slurm job each: a cell is one suite
with its thread counts, as `scripts/evo2/run.sbatch --list-cells` prints it
(`cpu/einsum` in the 1T, 4T and 8T rows, then `fft`, `small_work`,
`session_matrix`, `overhead_smoke`, `public_api`, `perf_issues`). Each cell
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
jobs run on `evo2` over ssh, so nothing stays resident there:

```bash
export EVO2_SSH=evo2                                # sbatch/sacct go over ssh
export EVO2_REPO_DIR=/path/on/evo2/tenferro-benchmark
scripts/evo2/submit_cells.sh                       # submit; prints the run dir
scripts/evo2/wait_cells.sh <run-dir>               # wait; one line per cell
scripts/evo2/aggregate_cells.sh <run-dir>          # render the pages once
```

The driver reads the cell table from the local `EVO2_WORKER` and submits
`EVO2_REMOTE_WORKER` (default: the same path). Set `EVO2_REMOTE_WORKER` when
the checkout is not at the same path on both hosts. The run dir must be on a
filesystem both the driver and the compute node see, because each job writes
its run list there. `EVO2_WORKER`, `EVO2_REMOTE_WORKER` and `EVO2_JOB_PREFIX`
are also what makes the driver runner-independent: a zen5 batch file that
prints the same five-column `--list-cells` table uses the same driver,
manifest and skip logic, with no evo2-specific branch in the driver.

`submit_cells.sh` submits one `sbatch --parsable` per cell (`--exclusive`,
`--nodes=1 --ntasks=1 --cpus-per-task=32`, `--chdir=<repo>`, the worker as
`--cell <id>`), into a run dir `$HOME/evo2-runs/<UTC timestamp>` unless
`--run-dir` is given. The driver passes
`EVO2_RUN_DIR` and `EVO2_REPO_DIR`, so the job uses this checkout even when the
driver runs from another directory. It writes `manifest.tsv` (cell, job id,
partition, time limit, budget) and `cells.tsv` (the table the run used) and
validates every cell before submitting anything, so a bad table never leaves a
half-submitted run behind. Re-running it on the same run dir submits only the
cells the manifest does not list yet. `--list` shows the partition and time
limit per cell without submitting (the first cell of a fresh run may move to
`bench` for the cold-build allowance described above), `--dry-run` prints the
`sbatch` commands, and `--cells a,b` submits a subset.

`wait_cells.sh` polls
`sacct -j <ids> -X -n -P -o JobID,State,ExitCode,Elapsed` until every cell is in
a terminal state and prints one line per cell in manifest order
(`cell=… job=… state=… exit=… elapsed=… result=ok|fail|pending`). It exits
non-zero when any cell failed or timed out, and re-running it prints the same
table and the same verdict, so it is safe to call again after a disconnect. A
pending job that disappears from `sacct` (or never appears) is failed after
`EVO2_WAIT_MAX_MISSES` consecutive poll(s) (default 3) instead of waiting
forever. `--once` polls once, `--timeout SECONDS` bounds the wait,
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
job_id=$(ssh evo2 "sbatch --parsable --chdir=<evo2-repo-path> scripts/evo2/run.sbatch")
ssh evo2 "until sacct -j ${job_id} -X -n -o State | grep -Eq 'COMPLETED|FAILED|CANCELLED|TIMEOUT|OUT_OF_MEMORY|NODE_FAIL'; do sleep 60; done; sacct -j ${job_id} --format=JobID,JobName,Partition,AllocCPUS,State,ExitCode,Elapsed -X"
```

`scripts/evo2/run.sbatch` refuses to run outside Slurm, checks the CPU model
(`Ryzen AI MAX+ 395`), verifies `cpufreq/boost=0`,
`scaling_max_freq=3000000`, and `scaling_governor=performance` (before and
after collection), builds `extern/tenferro-rs` at `pins/tenferro-rs.rev`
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

The sbatch spells out those calls (rather than relying on `run_all.sh`'s
follow-up defaults) and passes `RUN_FFT_SUITE=0 RUN_PUBLIC_API_SUITE=0
RUN_PERMUTATION_SUITE=0 RUN_PERF_ISSUES_SUITE=0 RUN_SMALL_WORK_SUITE=0
RUN_OVERHEAD_SMOKE_SUITE=0` to `run_all.sh`, because `run_all.sh`'s defaults
differ between its single- and multi-thread-count paths and a default change
must not silently add or drop a suite or a thread row. `cpu/permutation` runs
only when `RUN_PERMUTATION_SUITE=1` is exported in the submit environment
(Slurm propagates it). The suite set is the same one
`benchmark-weekly-zen5-cpu.yml` collects, and its `#SBATCH --time=12:00:00`
walltime (the workflow's `timeout-minutes: 720`) is the same budget; it also
has to cover the builds above and the post-collection rendering. The thread
rows are not identical: this fallback and the per-cell path run `cpu/fft` at
1T/4T, while the workflow's own `run_all.sh 1 4 8` collects its historical 8T
row under the `zen5-cpu` profile. A cell submitted by `submit_cells.sh`
gets its own `--time` instead (declared budget plus 10 minutes, plus the
first-cell build allowance described above, capped at 30 on `perf`). Pass a mode
argument (`main`, `public_api`, `perf_issues`, `fft`, `session_matrix`,
`small_work`, `overhead_smoke`, `permutation`) to run one part instead of
`all`: `main` is the `run_all.sh` row above without `public_api` and
`perf_issues`. Splitting a run across modes is the way to stay inside the 12 h
when a build is slow or a suite has to be repeated.

Under `PINNED_PLACEMENT=allocated` the 1T/4T/8T rows are *not* narrowed to
their declared masks (no per-row `srun --exact` is used): only the thread budget
is, and `measured_cpus` is the whole allocation. The sbatch also fails the job
after collection when an `cpu/einsum` run has no `julia_omeinsum_t*.log` arm.

## Why a self-hosted runner, and not the nightlies

The other choice in #515 was to add `amd-cpu` / `mac-cpu` to `maintained` so the existing
nightlies appear on the page. It was not taken:

- The nightlies run on GitHub-hosted runners with `BENCHMARK_ALLOW_BUSY_HOST=1`, no pinned
  rows, `PUBLICATION_GATE_PROFILE=quick`, and a VM whose CPU model is not fixed; their own
  workflow calls the results "reference-quality indicators only". `amd-cpu` no longer names
  the EPYC 7713P it was created for. Putting them on the page changes what the page claims.
- `AGENTS.md` links only the latest generation because people mistake old data for current;
  the 2026-10-28 decision replaced `amd-cpu` with `zen5-cpu` on the page.
- `regenerate_report_summaries.py --check` re-derives each maintained page from tracked run
  directories; `amd-cpu` / `mac-cpu` runs are local-only (`.gitignore`), so their pages
  could not be verified without changing the ingestion path as well.

## How a runner reaches the machine

A GitHub runner is pull-based: the runner process on the host polls GitHub over outbound
HTTPS, so the host needs no inbound port or public address.

1. An organisation or repository admin creates a registration token
   (*Settings → Actions → Runners → New self-hosted runner*, or
   `gh api -X POST repos/tensor4all/tenferro-benchmark/actions/runners/registration-token`).
2. On the host, as an unprivileged user, in a directory outside every checkout:

   ```sh
   ./config.sh --url https://github.com/tensor4all/tenferro-benchmark \
     --token <token> --name evo-zen5 --labels zen5-cpu --unattended
   sudo ./svc.sh install && sudo ./svc.sh start
   ```

   The job selects `[self-hosted, linux, x64, zen5-cpu]`; no other runner carries that label.
3. The runner service should start on the observer set:
   `systemctl edit actions.runner.*` with `CPUAffinity=4-11 16-23`. The collection step moves
   the runner processes to each row's observer set through the handshake helper.
4. The operator keeps `cpufreq/boost` at 0 and the governor at `performance`. The job checks
   both and fails if they are not set; it never changes them.

## Safety on a public repository

- The workflow triggers on `workflow_dispatch` only. No `pull_request` job
  targets the `zen5-cpu` label, so code from a fork never runs on the host. Keep it that
  way: a review must reject any workflow that adds `zen5-cpu` to a PR-triggered job.
- *Settings → Actions → General → Fork pull request workflows* should require approval for
  all outside collaborators.
- The result PR is opened with the ingestion App token and is never merged by the job.

## When the host is busy

The harness idle gate refuses a row whose measured CPUs were more than 5% busy. The job
then fails red rather than skipping, so the nightly monitor sees it. Re-dispatch it once
the host is quiet; do not set `BENCHMARK_ALLOW_BUSY_HOST`.
