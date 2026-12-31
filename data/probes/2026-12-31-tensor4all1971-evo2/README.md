# tensor4all-rs#1971 shared-prefix before/after probe on EVO-X2

Quiet-host evo2 measurement for `tensor4all/tensor4all-rs#1971`
(`perf(treetn): fold a branch node's first child once per shared prefix (#1962)`).

- **BEFORE (40-hex):** `c6fd85a96adb5de5d0881038f3a45944f0607d6b` — first parent of the
  merge commit (main before #1971).
- **AFTER (40-hex):** `a6c6cc77a586590422f7ef9df20dd90df5ab2751` — merge commit of PR #1971.
- **Harness:** the author's registered harness from
  `docs/experiments/issue-1962-shared-prefixes/` of tensor4all-rs (the suite is not in
  tenferro-benchmark or tensor4all-benchmark main): `probe/src/main.rs` and
  `probe/src/reference.rs` with `harness-Cargo.toml` and `harness-Cargo.lock`, built as
  `shared_prefixes` against each revision's crates. `main.rs` adds only a `--version`
  flag for the campaign-toolkit preflight; the measured paths are unchanged.
- **Scope:** the author's registered cases: `Complex64`, bonds 16, 64, 128, threads
  `1` and `4`, trees `comb`, `binary` (N = 1e5), `hub` (N = 1e4), `spread16` and
  `spread64` (N = 1e4), with the registered arms (`flat`, `flat_wide`, `flat_b4` …
  `flat_b65536`, `cand`, `cand_wide`, and the controls `ref`, `ref_fixed`,
  `ref_noshare`), 10 alternating paired rounds of 3 repetitions.
- **Cells:** one Slurm cell job per registered round (10 cells). Build job builds both
  revisions and is the `afterok` parent of every cell; cells are chained `afterany`.
  Each cell runs all 12 registered processes of its round in the registered order.
- **Recording:** every process writes `STATE`/`RUN`/`END` host-state records and the
  harness's sample and `SUMMARY` lines; the per-round logs concatenate with
  `results/header.txt` into the single log `report.py` parses. Every row records the
  full 40-hex revision, host `EVO-X2`, `nproc` 16, the Slurm job id and the core-0
  MHz, governor and boost recorded with the process.
- **Rehearsal on evo:** built both revisions and ran one full registered round
  (`round 1`) to its record file; one round took 17m15s, so the 10 rounds were split
  into 10 cells (each well below the 60-minute limit).
- **Data folder on evo2:** `/home/shinaoka/work/p398.3-tensor4all1971/`.
- **Harvest command:** `ssh evo2 'python3 ~/work/p398.3-tensor4all1971/harvest.py'`.
- **Slurm chain (submitted 2026-12-31):** build `10333` (`afterany:10332`, the
  last p398.2 job); cells `10334`–`10343`, one per round, each
  `afterok:10333` and `afterany` on the previous cell. Job names `p398.3-*`.
  The chain is pending behind 9797 and the p398.1/p398.4/p398.2 chains;
  its own wall time is about 3–4.5 h once it starts (build ~12 min + ten
  rounds of ~17–25 min each). All jobs were submitted through
  campaign-toolkit's `submit` module (`run_submit`), with the build's first
  dependency set by `scontrol update`.
