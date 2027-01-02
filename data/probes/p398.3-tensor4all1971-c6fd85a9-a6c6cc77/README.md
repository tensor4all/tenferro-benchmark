# p398.3 — tensor4all-rs#1971 shared-prefix before/after probe on EVO-X2

Quiet-host `EVO-X2` before/after measurement for `tensor4all/tensor4all-rs#1971`
(`perf(treetn): fold a branch node's first child once per shared prefix (#1962)`).

## Revisions (full 40-hex)

| label | revision | role |
|---|---|---|
| `BEFORE` (`base`) | `c6fd85a96adb5de5d0881038f3a45944f0607d6b` | first parent of the merge commit (`main` before PR #1971) |
| `AFTER` (`cand`) | `a6c6cc77a586590422f7ef9df20dd90df5ab2751` | merge commit of PR #1971 |

### Harness & Built Binaries (Job `10333`)

- **Harness:** author's registered harness from `tensor4all-rs`
  `docs/experiments/issue-1962-shared-prefixes/` (`probe/src/main.rs`,
  `probe/src/reference.rs`, `harness-Cargo.toml`, `harness-Cargo.lock`), built
  as `shared_prefixes` against each revision's crates. `main.rs` adds only a
  `--version` flag for preflight; measured paths are unchanged.
- **Harness provenance:** `harness_revision=2556a32c6315775818049f3d4b189265af71961b`,
  `probe_sha256=b4bb98e1f6d2143f40e6121aba8a7534eedfb7dfee32b522b305c0d56842ec81`,
  `reference_sha256=f0790f83e54980b304cff9ee7faf2ad3097857c3b7cd0ebb91559e94349190fd`.
- **Toolchain:** `rustc 1.99.1 (58cf8f9c3 2026-10-13)`, `cargo 1.99.1 (5f94df478 2026-08-27)`.
- **Built binary SHA-256 (`results/header.txt`, `results/build-10333/meta.txt`):**
  - `base`: `97cfa2e197b31f502dc95a82d9e109b63272f562bc25095928b67a267ccc6227`
  - `cand`: `b65994b682aa675626d47b853ae69815d8fd25db3333ede0f2f5aa4c29f8ffc4`

## Host, Slurm Configuration & Power/Clock Provenance

- **Host:** `EVO-X2` (`AMD RYZEN AI MAX+ 395 w/ Radeon 8060S`, kernel `7.0.0-44-generic`).
- **CPUs:** `nproc=16`, `nproc_all=16`, `alloc_cpus=0-15`. Each timed process is
  pinned with `taskset -c 0` (1T) or `taskset -c 0-3` (4T) and
  `RAYON_NUM_THREADS=1|4`.
- **Slurm allocation:** partition `perf`, `--exclusive`, `-N 1 -n 1 -c 16`,
  `--mem=29000M`, time limit `00:45:00` per job.
- **Boost & governor:** `governor=performance`, `boost=0`,
  `scaling_max_freq=3000000` (3.0 GHz cap) across all 16 online CPUs, verified
  before and after every job (`power_check: OK` in `results/*/meta.txt`) and
  recorded on all `72/72` `STATE`/`END` lines (`1` distinct setting:
  `governor=performance, boost=0`).
- **Recorded `core0_khz` (MHz) across the 72 process records (`36 STATE` + `36 END`):**
  - Overall: `2000.0–2994.2 MHz`, median `2975.0 MHz`.
  - `END` records (read immediately as each timed process finishes, `n=36`):
    `33/36` active at `2931.5–2994.2 MHz` (median `2979.7 MHz`), `3/36` at the
    `2000.0 MHz` idle floor.
  - `STATE` records (read immediately after the 2 s idle probe `sleep 2`, `n=36`):
    `22/36` at the `2000.0 MHz` idle floor, `14/36` at `2977.9–2993.8 MHz`
    (median `2988.6 MHz`).
- **Idle & load records:** `l3_busy_cpus` before every timed process was
  `0.00–0.03` (`≤ 1.0`, pass). Machine-wide `load1` was `≤ 3.48` on `71/72`
  records; the single exception was the very first `STATE` line of round 1
  (`load1=6.05` at `2026-12-31T15:54:13Z`, 32 s after build job `10333` ended
  with `CARGO_BUILD_JOBS=16`, while `l3_busy_cpus=0.00`). Because of that single
  post-build `load1` reading (`6.05 > 6`), `report.py` marks the `load1 ≤ 6`
  validity gate `FAIL`.

## Slurm Jobs (from `/var/log/slurm/jobcomp.log`)

Ten paired rounds were submitted on 2026-12-31 (`10333` build + `10334–10343`
rounds 1–10); rounds 4–10 (`10337–10343`) were cancelled before start, keeping
the 3 completed rounds (`10334–10336`, all `CELL_OK`). Timestamps below are
local time (JST) from `jobcomp.log`.

| job id | name | partition | node | CPUs | time limit | state | exit | start–end (JST) | `events.log` |
|---:|---|---|---|---:|---:|---|---|---|---:|
| 10333 | `p398.3-build` | `perf` | `EVO-X2` | 16 | 45m | `COMPLETED` | `0:0` | `2027-01-01 00:49:10–00:53:41` | `rc=0` |
| 10334 | `p398.3-round-01` | `perf` | `EVO-X2` | 16 | 45m | `COMPLETED` | `0:0` | `2027-01-01 00:53:41–01:00:54` | `rc=0, wall_s=431` |
| 10335 | `p398.3-round-02` | `perf` | `EVO-X2` | 16 | 45m | `COMPLETED` | `0:0` | `2027-01-01 01:00:55–01:08:15` | `rc=0, wall_s=440` |
| 10336 | `p398.3-round-03` | `perf` | `EVO-X2` | 16 | 45m | `COMPLETED` | `0:0` | `2027-01-01 01:08:15–01:15:38` | `rc=0, wall_s=441` |
| 10337–10343 | `p398.3-round-04`..`10` | `perf` | `(null)` | 0 | 45m | `CANCELLED` | `0:0` | cancelled `2026-12-31 15:37:09` | — |

## Harvest & Row Counts

`harvest.py` and `report.py` were updated from the fixed `ROUNDS=10` staging
default to auto-detect contiguous completed rounds (`--rounds 3` here; `report.py`
still defaults to `10` when `--rounds` is omitted). Running:

```sh
python3 harvest.py
```

produces `results/run.log`, `results/results.csv`, and `results/results.md`:

- **Timed processes:** `36` (`36 STATE`, `36 RUN`, `36 END` records across 3
  alternating rounds: odd rounds `base` then `cand`, even round `cand` then
  `base`).
- **Raw sample rows:** **4,320** `wall` sample lines (`1,440` sample groups ×
  `3` repetitions = `240` cases × `2` sides × `3` rounds × `3` reps; `0` stray
  lines, `0` missing groups).
- **Value-check summaries:** **180** `SUMMARY` lines, all `OK`; largest
  relative difference between arms across all cases is **`2.9e-15`** (`≤ 1e-10`,
  pass).
- **Aggregated case rows (`results/results.csv`):** **240** rows (`204`
  benchmark cases + `36` control cases `ref`, `ref_fixed`, `ref_noshare`; 9
  samples per side per case).
- **Control cases (`36` rows):** geometric mean `before/after = 0.982` (within
  `0.97–1.03`), range `0.873–1.05` (within `0.85–1.15`).
- **Primary gate (`binary`, bond `128`, `1T`, `flat_wide`):** `before/after =
  1.58` (95% bootstrap interval `1.58–1.72`, width/ratio `0.09 ≤ 0.2`, lower
  end `1.58 ≥ 1.3`, pass).

## Results Summary Table

Times below are pooled 9-sample medians (`base_ms` → `cand_ms`, from
`results/results.csv`). `before/after` is `report.py`'s paired median ratio
across the 3 rounds (`> 1.00` means AFTER is faster), with its 95% bootstrap
interval (`ci_low–ci_high`). `Δ (pooled)` is `(after - before) / before` on the
pooled medians (`-` is faster, `+` is slower). All 240 rows are in
`results/results.csv` and `results/results.md`.

### Key Speedups & Primary Arms

| tree | bond | threads | arm | before (ms) | after (ms) | before/after (95% CI) | Δ (pooled) |
|---|---:|---:|---|---:|---:|---:|---:|
| `binary` | 128 | 1 | `cand_wide` | 426.9 | 184.1 | 2.31 (2.31–2.44) | -56.9% |
| `binary` | 128 | 4 | `cand_wide` | 209.9 | 117.7 | 1.79 (1.78–1.80) | -43.9% |
| `binary` | 128 | 1 | `flat_b16384` | 469.1 | 231.8 | 2.00 (1.98–2.01) | -50.6% |
| `binary` | 128 | 4 | `flat_b16384` | 257.0 | 164.6 | 1.58 (1.53–1.60) | -36.0% |
| `binary` | 128 | 1 | `flat_b4096` | 474.3 | 237.5 | 1.99 (1.92–1.99) | -49.9% |
| `binary` | 128 | 4 | `flat_b4096` | 259.4 | 170.8 | 1.51 (1.51–1.52) | -34.1% |
| `binary` | 128 | 1 | `flat_wide` (primary) | 581.8 | 345.3 | 1.58 (1.58–1.72) | -40.7% |
| `binary` | 128 | 4 | `flat_wide` | 364.2 | 280.3 | 1.32 (1.24–1.33) | -23.0% |
| `binary` | 128 | 1 | `cand` | 556.9 | 505.9 | 1.10 (1.10–1.10) | -9.2% |
| `binary` | 128 | 4 | `cand` | 358.8 | 344.6 | 1.05 (1.03–1.05) | -4.0% |
| `binary` | 64 | 1 | `cand_wide` | 48.9 | 28.0 | 1.74 (1.74–1.77) | -42.6% |
| `binary` | 64 | 4 | `cand_wide` | 28.0 | 20.2 | 1.38 (1.36–1.39) | -27.7% |
| `binary` | 64 | 1 | `flat_b4096` | 83.2 | 63.6 | 1.31 (1.31–1.31) | -23.6% |
| `binary` | 64 | 4 | `flat_b4096` | 61.6 | 55.4 | 1.12 (1.10–1.13) | -10.0% |
| `binary` | 64 | 1 | `flat_wide` | 223.1 | 204.3 | 1.10 (1.04–1.12) | -8.4% |
| `binary` | 64 | 4 | `flat_wide` | 187.3 | 180.7 | 1.06 (0.97–1.16) | -3.5% |
| `comb` | 128 | 1 | `cand_wide` | 245.4 | 198.9 | 1.23 (1.17–1.24) | -18.9% |
| `comb` | 128 | 4 | `cand_wide` | 142.6 | 121.8 | 1.16 (1.14–1.18) | -14.6% |
| `comb` | 128 | 1 | `flat_b4096` | 295.8 | 244.3 | 1.22 (1.17–1.22) | -17.4% |
| `comb` | 128 | 4 | `flat_b4096` | 182.5 | 156.8 | 1.11 (1.10–1.17) | -14.1% |
| `comb` | 128 | 1 | `flat_wide` | 390.0 | 344.6 | 1.13 (1.11–1.14) | -11.6% |
| `comb` | 128 | 4 | `flat_wide` | 290.7 | 266.8 | 1.07 (1.06–1.13) | -8.2% |

Note: for `binary` bond 128 `1T` `flat_b4096`, the median of per-round medians
is `473.3 → 237.9 ms` while the pooled 9-sample median is `474.3 → 237.5 ms`.

### Default `flat` Arm (All Trees, Bond 128)

Default `flat` calls are broadly unchanged (within roughly `±2%` on `comb`,
`binary`, `spread64`, and `spread16` 1T), except `hub` bond 128 (slower in both
thread counts; see below) and `spread16` bond 128 4T (`261.7 → 275.9 ms`, `+5.4%`,
1T `-2.3%`):

| tree | bond | threads | arm | before (ms) | after (ms) | before/after (95% CI) | Δ (pooled) |
|---|---:|---:|---|---:|---:|---:|---:|
| `binary` | 128 | 1 | `flat` | 1669.6 | 1645.8 | 1.01 (1.01–1.02) | -1.4% |
| `binary` | 128 | 4 | `flat` | 1440.9 | 1423.9 | 1.02 (1.00–1.02) | -1.2% |
| `comb` | 128 | 1 | `flat` | 407.6 | 409.6 | 0.99 (0.97–1.03) | +0.5% |
| `comb` | 128 | 4 | `flat` | 279.5 | 280.9 | 1.00 (0.98–1.02) | +0.5% |
| `spread16` | 128 | 1 | `flat` | 322.4 | 314.9 | 1.02 (0.95–1.04) | -2.3% |
| `spread16` | 128 | 4 | `flat` | 261.7 | 275.9 | 0.95 (0.95–0.96) | +5.4% |
| `spread64` | 128 | 1 | `flat` | 265.4 | 268.0 | 0.99 (0.97–1.00) | +1.0% |
| `spread64` | 128 | 4 | `flat` | 170.5 | 168.7 | 1.01 (1.00–1.01) | -1.0% |
| `hub` | 128 | 1 | `flat` | 661.7 | 703.1 | 0.95 (0.91–0.95) | +6.3% |
| `hub` | 128 | 4 | `flat` | 683.3 | 720.6 | 0.95 (0.95–0.95) | +5.5% |

## Cases Slower Than 3% in Both Thread Counts

Exactly **two** `(tree, bond, arm)` configurations are slower by `> 3%` in both
`1T` and `4T`:

| tree | bond | threads | arm | before (ms) | after (ms) | before/after (95% CI) | Δ (pooled) | per-round `before/after` |
|---|---:|---:|---|---:|---:|---:|---:|---|
| `binary` | 16 | 1 | `flat_wide` | 144.0 | 151.5 | 0.91 (0.89–1.01) | +5.2% | `1.008, 0.909, 0.894` |
| `binary` | 16 | 4 | `flat_wide` | 145.7 | 159.2 | 0.90 (0.90–1.08) | +9.3% | `0.897, 0.897, 1.081` |
| `hub` | 128 | 1 | `flat` | 661.7 | 703.1 | 0.95 (0.91–0.95) | +6.3% | `0.949, 0.948, 0.912` |
| `hub` | 128 | 4 | `flat` | 683.3 | 720.6 | 0.95 (0.95–0.95) | +5.5% | `0.949, 0.950, 0.950` |

1. **`binary`, bond `16`, `flat_wide`:** bimodal across rounds (`~144 ms` vs
   `~160 ms`). Per-round medians are `[144.0, 145.7, 143.3]` vs
   `[142.9, 160.2, 160.3]` ms at 1T (median-of-rounds `144.0 → 160.2 ms`,
   `+11.3%`; paired ratio `0.909`, `+10.0%`) and `[144.2, 144.5, 159.0]` vs
   `[160.8, 161.1, 147.1]` ms at 4T (median-of-rounds `144.5 → 160.8 ms`,
   `+11.3%`; paired ratio `0.897`, `+11.5%`). Both 95% intervals cross `1.0`,
   and `4T` is flagged by `report.py` as unresolved (interval width `> 20%`).
2. **`hub`, bond `128`, `flat`:** consistently slower across all 3 rounds in
   both thread counts — `661.7 → 703.1 ms` (`+6.3%` pooled; paired `before/after
   = 0.948`, `+5.5%`) at 1T, and `683.3 → 720.6 ms` (`+5.5%` pooled; paired
   `before/after = 0.950`, `+5.3%`) at 4T. `hub 128 1 flat` is the single case
   whose upper 95% CI bound (`0.9486`) falls below `report.py`'s `0.95`
   non-regression floor.

Other non-control cases exceeding `+3%` in only one thread count:
`comb` bond `64` `4T` `flat` (`+3.7%`, 1T `+2.9%`), `comb` bond `128` `1T`
`flat_b16` (`+4.0%`, 4T `+0.3%`), `spread16` bond `128` `4T` `flat` (`+5.4%`,
1T `-2.3%`), `spread64` bond `64` `1T` `flat` (`+4.5%`, 4T `+2.0%`), and
`spread64` bond `64` `1T` `flat_wide` (`+8.2%` pooled / paired `before/after =
1.004`, 4T `-0.8%`).

## Files

- `results/results.csv`, `results/results.md` — 240-row harvested summary table
  and `report.py` gate report for the 3 completed rounds.
- `results/run.log` — concatenated log (`header.txt` + `round-01..03/run.log` +
  `COMPLETE`), 4,320 sample lines and 180 `SUMMARY` lines.
- `results/header.txt`, `results/build-10333/`, `results/round-0{1,2,3}/` — raw
  per-job metadata, build smoke logs, and per-round logs.
- `logs/` — sanitized Slurm stdout logs for jobs `10333–10336`.
- `events.log`, `jobs.tsv`, `harness_revision.txt` — chain event log, submitted
  Slurm job table, and harness commit SHA.
- `probe/`, `harness-Cargo.toml`, `harness-Cargo.lock`, `guard.sh`,
  `job.sbatch`, `setup.sh`, `harvest.py`, `report.py` — probe harness and
  harvest scripts.
