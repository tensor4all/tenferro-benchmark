# p445.1 vs 1ea475cd — tenferro-rs#3539 at 681245b3 against the T14 gate head 1ea475cd

Quiet-host evo2 comparison of `tensor4all/tenferro-rs` PR #3539 head
`681245b31c50cc5761f05fabbcbd94d9e6035ff0` (AFTER) against the T14 gate head
`1ea475cd3ca248c08965080c89bb9b59553df6fe` (BEFORE), covering the five repaired
stage-2 ops (Reduce, Slice, Reshape, Softmax, Norm). Requested by the owner's
2027-01-02 item 2.

## Revisions and overlay

- **BEFORE (T14 gate head):** `1ea475cd3ca248c08965080c89bb9b59553df6fe`
  (production code entirely this commit), with the five expanded gate example
  sources overlaid from `681245b31c50cc5761f05fabbcbd94d9e6035ff0` so the
  harness is identical in both arms (same approach as p445.1's BEFORE):
  `crates/tenferro-ops/examples/{reduce,indexing,structural,softmax,norm}_cpu_overhead_gate.rs`.
  The BEFORE tree is a `git archive` of `1ea475cd...` from the evo2 tenferro-rs
  checkout with those five files copied from the AFTER tree; its SHA-256
  manifest and the five example hashes are verified by every build/cell job.
- **AFTER (pr_head):** `681245b31c50cc5761f05fabbcbd94d9e6035ff0`
  (tenferro-rs#3539 head; same tree as p445.1's AFTER).
- **Overlay ids:** example sources from `681245b31c50cc5761f05fabbcbd94d9e6035ff0`
  (identical to `a0ddf738609b832a1e0f0ad58bfdaf7691fd14e0`, the harness revision
  of the PR body's local table).

Example SHA-256 (identical both arms):
- reduce `df1b365ef8ac491a4b4b5ed1518b9c2aa3468ff93dfc0172cac2621ba6d7d2a7`
- indexing `d413967562cda9d0365bdd79105201ae31f2e86e70ff7c80bb424bb3daf8e57e`
- structural `75714def477a7e7eeb8d48cd80bc1a9767a8589935f508fe1a492e04fe131459`
- softmax `e73c6048236fd012547c141a91104858edea5102e4d4fc4c5e7bc569c2a77c4a`
- norm `d9b8ffa10ba40ab8b4f769ec7567c75f15d81b76358934a086517d6f0b9c8e03`

Binary SHA-256: pending the two build jobs (recorded in
`logs/build-before.meta.txt` / `logs/build-after.meta.txt` on evo2 and in the
harvest).

## Cells (33 per launch)

The p445.1 33-cell list restricted to the five lengths 4, 64, 1024, 16384,
262144, keeping the strided/masked cells at n=64:

- Reduce: `sum` n=4, 64, 1024, 16384, 262144; `sum_keepdims` n=4, 1024;
  `sum_strided` n=64 (stride 2).
- Slice: `slice_step2` n=4, 64, 1024, 16384, 262144; `slice_strided_in` n=64.
- Reshape: `reshape` n=4, 64, 1024, 16384, 262144; `reshape_strided_in` n=64.
- Softmax: `softmax` n=4, 64, 1024, 16384, 262144; `softmax_strided_in` n=64;
  `softmax_masked` n=64.
- Norm: `layer_norm` n=4, 64, 1024, 16384, 262144; `layer_norm_strided_in` n=64.

Gate rows: n=4 of the five main cases (limit 60 ns); the other 28 rows are
report-only.

## Protocol

- **Launches:** 5 launches per arm per cell, alternating
  (`A B A B A / B A B A B`, 5 rounds = 10 launches per suite, 5 per arm), all
  five suites in every launch.
- **Pins:** 1T `taskset -c 0` (job `10897`); 4T `taskset -c 0-3` (job `10898`,
  `afterany:10897`). The five gate harnesses are single-threaded by design (one
  process, one thread), so the 4T job differs only in the allowed CPU set.
- **Host / profile:** `EVO-X2` (AMD Ryzen AI MAX+ 395), Slurm partition `perf`,
  `--exclusive`, fixed profile (governor `performance`, boost `0`,
  `scaling_max_freq=3000000`), verified before/after every launch; 1 ms
  `scaling_cur_freq` sampler on observer CPU 8; MHz median/p5/p95 per row.
- **Plain environment:** the six thread-limit variables (`OMP_NUM_THREADS`,
  `OPENBLAS_NUM_THREADS`, `MKL_NUM_THREADS`, `BLIS_NUM_THREADS`,
  `RAYON_NUM_THREADS`, `NUMEXPR_NUM_THREADS`) unset.
- **Idle gate:** 3 s (`BENCHMARK_IDLE_WINDOW_SECONDS=3`,
  `BENCHMARK_IDLE_MAX_BUSY=0.05`) before every launch.
- **Builds:** two Slurm jobs on evo2 (`-j4`, 4 CPUs, 30 min, nice 16000,
  `CARGO_TARGET_DIR` inside the work folder, rustc 1.100.1):
  `A-p445.1-vs1ea-build-before` job `10893`,
  `A-p445.1-vs1ea-build-after` job `10895`.
- **Cells:** `A-p445.1-vs1ea-cell-1t` job `10897` (`afterok:10893:10895`,
  15 min, nice 14500); `A-p445.1-vs1ea-cell-4t` job `10898`
  (`afterok:10893:10895,afterany:10897`, 15 min, nice 14500). Both the 1T and
  4T cell jobs were submitted.
- **Work folder:** `~/work/p445.1-3539-vs-1ea475cd` on evo2. Scripts start with
  `cd "$SLURM_SUBMIT_DIR"` and were submitted from the work folder.

## Harvest

From the probe directory once results are copied into `results/`:

```sh
python3 scripts/harvest.py .
```

Reads `results/cells-t<1|4>-<job>/{before,after}/launch-*-<suite>/rows.tsv` and
writes `rows.tsv`, `rows.csv`, `summary-arms.tsv`, `table.tsv`, `table.csv`,
`table.md`.

## Status

Build and cell jobs submitted; results not yet harvested (the worker ends the
turn after submission and one queue check).
