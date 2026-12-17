# Result Layout and Metadata

`suite_id` identifies the workload. `target_profile` identifies the hardware
profile where the suite was run.

Current target profiles:

- `evo2-zen5-16c` (maintained CPU profile: AMD Ryzen AI MAX+ 395 via Slurm;
  canonical Pages CPU section, `history.html`, trend charts, and `README.md`)
- `nvidia-gpu` (maintained GPU profile: NVIDIA A100; canonical Pages GPU section,
  `history.html`, and `README.md`)
- `amd-cpu`, `mac-cpu` (GitHub-hosted nightly/weekly profiles from
  `benchmark-nightly-linux-cpu` and `benchmark-nightly-mac-cpu`: published on
  Pages in a separate "GitHub-hosted runners (reference only)" section, never
  mixed into canonical pages. Overview and latency overview pages are under
  `_site/hosted/<profile>/`; suite pages are under `_site/<profile>/cpu/`.)
- `ryzen-9955hx-cpu` (optional manual reference CPU profile), `zen5-cpu`,
  `mac-gpu` (historical: kept in `result/` and git history, not published on Pages)
- `linux-cpu` is retired (2026-11-02): kept in `result/linux-cpu/` as history
  only, see [result/linux-cpu/RETIRED.md](../result/linux-cpu/RETIRED.md)

Latest human-facing reports are kept under `result/<target_profile>/...`:

```text
result/
  zen5-cpu/
    cpu/einsum.md
    cpu/cpu_ops.md
    cpu/linalg_jvp_vjp.md
    cpu/permutation.md
  mac-cpu/
    cpu/einsum.md
    cpu/cpu_ops.md
    cpu/linalg_jvp_vjp.md
    cpu/permutation.md
  amd-cpu/
    cpu/einsum.md
    cpu/cpu_ops.md
    cpu/linalg_jvp_vjp.md
    cpu/permutation.md
  nvidia-gpu/
    gpu/dense.md
    gpu/einsum.md
    gpu/elementwise.md
    gpu/sparse.md
    gpu/linalg_jvp_vjp.md
    gpu/linalg_ad_latency.md
    gpu/permutation.md
```

`gpu/linalg_jvp_vjp` holds GPU-sized AD rows; `gpu/linalg_ad_latency` holds the
n=2, 4, 8 single-call latency/overhead rows (device kernel time is a small
fraction there, so it is not a throughput report).

Raw run data is written under `data/results/<target_profile>/<suite_id>/<timestamp>/`:

```text
data/results/mac-cpu/cpu/einsum/<timestamp>/run.yaml
data/results/mac-cpu/cpu/permutation/<timestamp>/run.yaml
data/results/amd-cpu/cpu/einsum/<timestamp>/run.yaml
data/results/nvidia-gpu/gpu/dense/<timestamp>/run.yaml
data/results/nvidia-gpu/gpu/permutation/<timestamp>/run.yaml
```

Historical report files are not maintained. Use git history to inspect older
latest reports.

`run.yaml` records:

- `target_profile`
- `suite_id`
- suite file path
- timestamp
- tenferro-rs path, commit, dirty state, and features
- host CPU/OS metadata
- controlled thread environment variables
- BLAS provider for tenferro
- PyTorch/JAX provider metadata
- CUDA metadata for GPU runs where available

The benchmark repository commit is intentionally not stored in `run.yaml`; the
result file's git history already records it. A dirty `extern/tenferro-rs`
checkout is valid for benchmark runs. `tenferro_rs.dirty` records that state
alongside the measured tenferro commit.

## Machine-readable summaries

Each maintained report has a machine-readable sidecar written by the same
formatter that writes the Markdown, from the same records:

```text
result/nvidia-gpu/gpu/dense.summary.json
result/mac-cpu/cpu/einsum.summary.json
```

The sidecar uses schema version 1 (`summary-schema-v1`):

```json
{
  "schema_version": 1,
  "target_profile": "nvidia-gpu",
  "suite_id": "gpu/dense",
  "timestamp": "2026-10-16T23:51:16.689453+00:00",
  "tenferro_commit": "2754c8c85dcc35c1b63cb7bbdd94ddfd7ea5746e",
  "hardware": {"gpu": "NVIDIA A100 80GB PCIe"},
  "unit": "ms",
  "rows": [
    {"case": "dense_matmul_f64_3072", "group": "matmul",
     "backend": "tenferro-cuda-eager", "median": 1.23,
     "iqr": 0.01, "status": "ok", "verified": true}
  ]
}
```

A row may also carry `"reason": "..."` when a backend is `unsupported` for
a recorded harness-policy reason (for example a backend with no equivalent
public operation). The dashboard treats those as neutral
"not measured" rows rather than anomalies; an `unsupported` row without a
recorded reason stays an anomaly.

New `cpu/perf_issues` records distinguish an unavailable reference runtime
(`skipped`, with a reason and no samples) from an execution or numerical-check
failure (`failed`). The report's case-status table includes a `skipped` column;
`perf_issues.summary.json` includes run-level `counts`, including `failed` and
`skipped`, alongside the per-row status/reason. Skipped rows are accounted for
but never counted as executed, passed, or complete coverage. They do not make
`run_all.sh` fail when `failed=0` and `missing=0`. See the
[reference runtime search order](../mwe/cpu_followup/README.md#reference-runtime-discovery-in-cpuperf_issues).

Older raw runs and result files are immutable: their recorded failures are not
reclassified, and rendering legacy records retains their original accounting
format. These changes apply to newly collected records only. Runtime discovery
and execution-only checks establish no performance claim.

Backends keep their report column ids (`tenferro-cuda-eager`,
`tenferro-cuda-trace`, `pytorch-cuda`, `jax-cuda`, `cublaslt`, ...; CPU suites
their own ids and thread counts). `unit` is `ms` for the dense/linalg/permutation
suites and `ns/op` for `*/perf_issues`. CPU pages and their sidecars are
published from explicitly selected run directories, and every maintained page is
checked against them:

```bash
uv run python scripts/regenerate_report_summaries.py --publish \
    data/results/zen5-cpu/cpu/perf_issues/20261028_101500
uv run python scripts/regenerate_report_summaries.py --check
```

`--publish` renders the selected runs with `scripts/render_run.py` and writes
`result/<profile>/<group>/<suite>.md` plus its `.summary.json`, where `<group>`
is the one the suite declares (`cpu` or `gpu`); the summary names the source runs
and their recorded conditions. GPU public-API pages are published from the run
directory the same way:

```bash
uv run python scripts/regenerate_report_summaries.py --publish \
    data/results/nvidia-gpu/gpu/linalg_public_api_throughput/20261102_210935
```

`--check` re-renders every `cpu` page of the maintained profiles from those
sources and fails on a byte difference; pages whose raw records are not in git
yet are listed in `benchmarks/unverified-pages.txt` and reported as UNVERIFIED.
GPU pages are published from their run the same way, but no `nvidia-gpu` profile
is maintained yet and their raw runs are gitignored, so `--check` does not cover
them.

GPU sidecars are rebuilt from the local raw runs (gitignored) with:

```bash
uv run python scripts/regenerate_report_summaries.py
uv run python scripts/regenerate_report_summaries.py --profile nvidia-gpu
uv run python scripts/regenerate_report_summaries.py --dry-run
```

A page names the run it was rendered from, and that run is the only source: a
run directory spelled with the suite name the page's suite had at collection time
(for example `gpu/linalg_public_api`, before it was split into
`gpu/linalg_public_api_throughput` and `gpu/linalg_public_api_latency`) is used
as named. A named run that is not available locally, or a record that no longer
carries a field the page needs, fails the regeneration with the run and the
missing field named. It never falls back to the newest local run, and a page it
cannot verify is not reported as regenerated.

## Dashboard

`scripts/generate_dashboard.py` renders the static GitHub Pages dashboard
(`index.html` plus one page per report). It reads the summaries and computes
geometric-mean tenferro/reference ratios from one per-suite mapping table:

- Operation suites default to `vs PyTorch` and `vs JAX` over the tenferro
eager/trace arms.
- `gpu/permutation` uses `vs PyTorch` and `vs cuTENSOR` over the
`tenferro-cuda-transpose`, `to_contiguous`, and `destination-reuse` arms.
- `gpu/perf_issues` uses `vs reference`, pairing each tenferro case with its
`reference_for` arm from `data/instances/gpu_perf_issues.json`; the suite page
lists the worst ratios.
- `gpu/sparse` has no tenferro column and stays `-`.

Landing-page bars keep the absolute times behind every ratio. A bar label reads
`trace 2.05x · 12.3 / 6.02 ms` (contender median / baseline median, three
significant digits, with the unit on each value when it is not `ms`), the bar
tooltip carries both medians and their IQRs, and each suite block states the
worst-case baseline time (`baseline PyTorch · worst case 2.54 ms`) so a ratio
is read against the size of the workload it came from. JAX and cuTENSOR arms
keep their own bars, so a case where tenferro beats PyTorch but loses to JAX
shows both.

A cell whose `iqr` is more than `0.2` of its own `median` is marked noisy: its
ratio is written `~2.65x` instead of `2.65x`, the bar carries a `noisy` badge,
and the chart legend states the threshold and that the ratio is indicative.
Either side being spread out is enough, since both medians feed the ratio. Set
`DASHBOARD_NOISY_IQR_RATIO` to change the threshold for one generation.

A page aggregates suites collected on different days, so the profile header reads
`dates: 2026-10-17 – 2026-11-03 · 7 suites` plus `N suites older than 14 days`, and
every suite block carries `collected <date> · <n> days old` with a `stale` badge
past `14` days. Ages are measured from the newest collection on that page, which
the header names, never from the build clock: the same committed results render
the same HTML. When the page spans more than `7` days a top notice says the page
mixes collection dates, and that a block's date and the `fail` badges inside it are
two different axes. A report whose date was never recorded says so and names why
(no summary sidecar) with the run stamp in its body or its commit date marked
`estimated`.

No case is dropped for an arm that failed. Every row whose `status` is not `ok`
stays in the table's `not ok` column as a `fail` badge (or the recorded status name
such as `unsupported`) with the backend and the reason, and the arms that did run
keep their numbers and bars; the case is drawn in the chart with a `fail` line
instead of a bar. A row whose record carries no `reason` shows its recorded
`status` when that word says more than the badge (`runtime_failed`, `missing`,
`timeout`; a plain `failed` adds nothing to `fail`), because that word is the
explanation the record has: `fail` alone cannot tell a crash from a wrong number,
and the page never invents a reason of its own. `non-ok cases` counts are a
summary of those rows, never a replacement for them.

Anomaly flags are `eager/torch >= 1.5`, `eager/jax >= 3`, `trace/eager >= 1.3`,
a genuine tenferro status anomaly (failed/error/verification failure/missing or
an `unsupported` row without a recorded reason), or a `>= 1.25x` regression
against the previous committed summary for the same suite and hardware. Policy
`unsupported` rows are counted separately in the neutral "not measured" column.
The Pages publish workflow checks out with `fetch-depth: 0` so the regression
comparison can walk `git log`.

```bash
uv run --no-project --python 3.12 --with-requirements scripts/dashboard-requirements.txt \
  python scripts/generate_dashboard.py --result-dir result --output-dir _site --git-repo . \
  --hosted-profile amd-cpu --hosted-profile mac-cpu
```

The collection workflows upload raw bundles. `ingest-results.yml` validates one
explicit successful main run and commits accepted reports, summary sidecars
and provenance. `publish-results.yml` only renders these committed results and
deploys Pages (canonical dedicated-hardware profiles `evo2-zen5-16c` and
`nvidia-gpu`, plus `amd-cpu` and `mac-cpu` in a separate GitHub-hosted
reference-only section); it has no artifact download or run-discovery stage. Renderer-only
changes publish directly. Ingestion explicitly triggers Pages after its bot
commit. The Linux nightly writes the hosted reference-only `amd-cpu` profile;
the retired `linux-cpu` profile is never written and its reports are history only.

Suite pages link the exact accepted run and raw artifact, show its API-recorded
expiry, and expose the provenance/digests JSON. Raw artifacts can expire without
changing the committed report or causing a fallback to another run. Legacy
reports remain readable with an explicit missing-provenance label. Rendering
uses neither the network nor filesystem modification dates for result data.
See [the ingestion contract and recovery procedure](result-ingestion.md).
