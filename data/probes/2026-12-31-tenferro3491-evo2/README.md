# tenferro-rs#3491 QR PositiveDiagonal before/after probe on EVO-X2

Quiet-host evo2 measurement for `tensor4all/tenferro-rs#3491`
(`perf(linalg): use tlinalg::qr::qr_positive_into on CPU QR path`).

- **BEFORE (40-hex):** `7e677e6b8c1b11912cc45eac44556aa4511ee8eb` — the real
  merge-base of the PR head with `origin/main`, verified an ancestor of
  `origin/main` (never the first parent of a merge commit).
- **AFTER (40-hex):** `9362b0f41ceb52994a54cf8800073cc5ccd973a9` — PR #3491 head.
- **Harness:** this directory. The probe is `probe/src/main.rs`, built inside
  each tenferro-rs worktree as the `tenferro-linalg` example
  `qr_gauge_probe` (uses each revision's workspace lockfile). Cells are
  `qr_with` and `qr_into` with `QrGauge::PositiveDiagonal`, shapes
  `256x128` and `768x384`, dtypes `f64` and `c64` (8 cells), thread counts
  `1T` and `16T` (one Slurm cell job per thread count). Each cell runs 2
  warmups and 11 timed reps; before/after alternate ABBA for 4 rounds
  (`before r1`, `after r1`, `after r2`, `before r2`, `before r3`, `after r3`,
  `after r4`, `before r4`).
- **Recording:** every row records the full 40-hex revision under test, host
  `EVO-X2`, `nproc` / `nproc_all` (`nproc` reports 1 because cell jobs set
  `OMP_NUM_THREADS=1`, `nproc --all` is 16, allocated CPUs `0-15`), measured CPU
  MHz (median/min/max and sample count), governor, boost, Slurm job id, thread
  count and CPU list.
- **Slurm chain (evo2):** build job (both revisions) gates both cell jobs with
  `afterok`; the 16T cell job also waits on the 1T cell job with `afterany`.
  All jobs use `--exclusive`, `partition=perf`, at most 60 minutes each. All
  jobs are held immediately after submission; the lead releases them in order.
- **Data folder on evo2:** `/home/shinaoka/work/p395.1-tenferro3491/`
  (harness worktrees and target dirs are kept outside the shared data folder).
- **Harness revision:** `f817e5f25169abcab266cc64022290f194784243`.
- **Slurm chain completed:** build `10258`, 1T cell `10259`, 16T cell `10260`
  (`afterok:10258` / `afterok:10258,afterany:10259`); see `jobs.tsv`.

Results are recorded in `rows.tsv`, `cells/` (both 1T and 16T rows per cell),
`summary.md`, `summary.json` and `jobs.tsv`; all rows were harvested from the
completed chain.
