# p445.1 — evo2 before/after rows for tenferro-rs#3539 (T14b, five stage-2 ops)

Quiet-host evo2 before/after timing rows for `tensor4all/tenferro-rs` PR #3539
(branch `redesign/one-route`, T14b: Reduce, Slice, Reshape, Softmax, Norm CPU
dispatch overhead), requested by the owner's merge condition.

- **BEFORE (pr_base):** `555aa459d1314bff57befeae1ac8eb0e66e7bb52` — PR base on
  `redesign/one-route`. Production code is entirely this base commit; the five
  expanded gate harness examples are overlaid from `681245b3` (identical to
  `a0ddf738609b832a1e0f0ad58bfdaf7691fd14e0`, the harness revision of the PR
  body's local table), because the base tree still has the pre-expansion
  harnesses without the 16384/262144/strided/masked cells. The before/after
  trees are `git archive <rev>` extractions (BEFORE with the five example files
  overlaid); each job verifies a SHA-256 manifest of its tree plus the five
  example hashes.
- **AFTER (pr_head):** `681245b31c50cc5761f05fabbcbd94d9e6035ff0` — PR head.
- **Harness:** `crates/tenferro-ops/examples/{reduce,indexing,structural,softmax,norm}_cpu_overhead_gate.rs`
  at AFTER (the same five files as the PR body's local table). Each binary is
  one process, one thread, release build, default features, baseline target
  features, 30 balanced blocks per case, median of 30 paired per-call
  differences (`ours - bare`), A/A control `<= max(5 ns, 10% of bare median)`.
  Example SHA-256 (identical BEFORE/AFTER):
  - reduce `df1b365ef8ac491a4b4b5ed1518b9c2aa3468ff93dfc0172cac2621ba6d7d2a7`
  - indexing `d413967562cda9d0365bdd79105201ae31f2e86e70ff7c80bb424bb3daf8e57e`
  - structural `75714def477a7e7eeb8d48cd80bc1a9767a8589935f508fe1a492e04fe131459`
  - softmax `e73c6048236fd012547c141a91104858edea5102e4d4fc4c5e7bc569c2a77c4a`
  - norm `d9b8ffa10ba40ab8b4f769ec7567c75f15d81b76358934a086517d6f0b9c8e03`
- **Cells (33 per launch, the PR body local table's rows):**
  - Reduce: `sum` n=4, 64, 1024, 16384, 262144; `sum_keepdims` n=4, 1024;
    `sum_strided` n=64 (stride 2).
  - Slice: `slice_step2` n=4, 64, 1024, 16384, 262144; `slice_strided_in` n=64.
  - Reshape: `reshape` n=4, 64, 1024, 16384, 262144; `reshape_strided_in` n=64.
  - Softmax: `softmax` n=4, 64, 1024, 16384, 262144; `softmax_strided_in` n=64;
    `softmax_masked` n=64 (masked case).
  - Norm: `layer_norm` n=4, 64, 1024, 16384, 262144; `layer_norm_strided_in` n=64.
  - Gate rows: n=4 of the five main cases (limit 60 ns); all other rows report-only.
- **Host / frequency:** `EVO-X2` (AMD Ryzen AI MAX+ 395), Slurm partition
  `perf`, `--exclusive`, fixed profile (governor `performance`, boost `0`,
  `scaling_max_freq=3000000`); per-row MHz median/p5/p95 recorded by a 1 ms
  sampler on an observer CPU.
- **Protocol:** class A; two build jobs (`-j4`, 4 CPUs, 30 min, nice 13000),
  one per head, recording both binary sha256 values; cell jobs 15 min, nice
  11500, one per pin (1T `taskset -c 0`, 4T `taskset -c 0-3`; the five gate
  harnesses are single-threaded by design, so the 4T job differs only in the
  allowed CPU set), all five suites in each job, BEFORE/AFTER ABBA order,
  3 rounds (6 launches per arm per suite), plain environment (six thread-limit
  variables UNSET), 3 s idle gate (`BENCHMARK_IDLE_WINDOW_SECONDS=3`,
  `BENCHMARK_IDLE_MAX_BUSY=0.05`) before every launch. Every launch records
  host, nproc, Cpus_allowed_list, thread-limit env SET/UNSET, exact command,
  binary sha256 and Slurm job id; every row records MHz median/p5/p95.
- **Jobs:** build-before `10877` (30 min, nice 13000, 4 CPUs, `-j4`),
  build-after `10878` (30 min, nice 13000, 4 CPUs, `-j4`); cell 1T `10879`
  (`afterok:10877:10878`, 15 min, nice 11500, pin `taskset -c 0`); cell 4T
  `10880` (`afterok:10877:10878,afterany:10879`, 15 min, nice 11500, pin
  `taskset -c 0-3`). Work folder on evo2: `~/work/p445.1-3539-681245b3`.
- **Harvest:** `python3 scripts/harvest.py .` from this probe directory.
