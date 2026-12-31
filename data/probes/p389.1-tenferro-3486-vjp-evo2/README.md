# tenferro-rs#3486 SoftmaxRow VJP before/after probe on EVO-X2

Quiet-host evo2 measurement for `tensor4all/tenferro-rs#3486`
(`refactor(cpu): route SoftmaxRow VJP (short contiguous and tiled) through
strided_nn::row`, slice B of #3475).

- **BEFORE (40-hex):** `3ad34cdb6f4fb9ea16d710a921764c43fc4bea87` — the real
  merge-base of PR #3486 with `origin/main`, verified an ancestor of
  `origin/main` (never the first parent of a merge commit).
- **AFTER (40-hex):** `ce5ea26abbb0d127b87583c53e5b64799a55a2e3` — PR #3486 head.
- **Harness:** `softmax_row.rs` from `tenferro-benchmark#725`
  (`data/perf/2026-12-30-softmax-row-strided639-83a73842/softmax_row.rs`,
  sha256 `3b289690c962ca7d778ee1827c96b6e8311a4e62583d9d323cc3d76b78c48a2e`),
  copied over `crates/tenferro-ad/benches/softmax_row.rs` in both revisions.
  Both revisions already resolve `strided-*` 0.19.6 from crates.io, so no
  strided patch is used.
- **Scope (tenferro-rs#3475/#3486):** the softmax VJP cells: forms `softmax`,
  `log_softmax`, `masked_softmax`, `masked_log_softmax`; dtypes `f32` and
  `f64`; shapes/axes `1024x1024` axis 0 and 1, `16x16` axis 0 and 1, and
  `262144x4` axis 0 (the unchanged slice-C control); modes `eager_backward`
  and `traced_forward_backward`; thread counts `1` and `8`. That is 20 cells
  per (threads, form) and 160 paired cases over the 8 cell jobs.
- **Cells / chain:** one build job builds both revisions and is the `afterok`
  parent of 8 cell jobs (2 thread counts x 4 forms); cells are chained
  `afterany`. Each cell runs its 20 cases in alternating ABBA rounds
  (`before r1`, `after r1`, `after r2`, `before r2`, `before r3`, `after r3`,
  `after r4`, `before r4`).
- **Recording:** every row records the full 40-hex revision under test, host
  `EVO-X2`, `nproc` 16, measured CPU MHz, governor, boost, thread count, CPU
  list and Slurm job id. Raw Criterion output is removed after each run's
  `rows.tsv` is written; the per-run meta, frequency samples and log are kept.
- **Data folder on evo2:** `/home/shinaoka/work/p389.1-tenferro3486/`
  (checkouts and target dirs are kept in the evo-w8 slot on evo2).
- **Harvest command:** `bash data/probes/p389.1-tenferro-3486-vjp-evo2/harvest.sh`
  (on evo; pulls results from evo2 and writes `rows.tsv` and `summary.tsv`).
- **Harness revision:** `eb27617abadfd079fd9dc9b9e28558089ca6ec78`.
- **Rehearsal on evo:** build of both revisions (10m02s), cell `1 softmax`
  (one paired round: 245s + 255s, 20 rows each side) and cell `8 log_softmax`
  (248s + 248s, 20 rows each side) all passed to their record files. One run
  is ~4m10s, so the 8 runs of a cell are ~33-34 min, below the 45 min split
  threshold.
- **Slurm chain (submitted 2026-12-31):** build `10360` (`afterany:10332`, the
  last p398.2 job); cells `10361`-`10368` (t1-softmax, t1-log, t1-masked,
  t1-masked-log, t8-softmax, t8-log, t8-masked, t8-masked-log), each
  `afterok:10360` and `afterany` on the previous cell. All jobs are pending
  behind the earlier chains; own wall time once started is ~10 min build +
  8 x ~34 min cells (~4 h 40 min). See `jobs.tsv`.
