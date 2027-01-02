# p455.4 — threadteam-rs#157 at 35bdd415 evo2 probe

Probe for `tensor4all/threadteam-rs#157` (PR: `feat(team): pin once per Team,
non-blocking pre-wake on team entry (#154)`) on `EVO-X2`.

## Revisions (full 40-hex)

- **Arm A (base, `main`):** threadteam `858b2908b04ce605d54574690e479a5a8747acb0`
  (`tests: skip the hot section shape on oversubscribed hosts (#156)`).
- **Arm B (PR head):** threadteam `35bdd4152968c7a70f5e408b31e03e0ff1bbe8cf`
  (`Say in the Exec::team docs what it does on a Team's token (#154)`).

The probe crate is `tt157-probe` with `colmat =0.37.2`
(`default-features = false`, `features = ["std", "threadteam"]`),
`tenferro-cpu =0.19.1` (`default-features = false`,
`features = ["dtype-c64", "route-report"]`), `tenferro-tensor =0.19.1`, and
`[patch.crates-io] threadteam` pointed at each arm's source tree.

## Target repository choice

The issue/PR text names no benchmark repository or probe format. This job's
checkout is `tensor4all/tenferro-benchmark`, and the owner's cell list includes
tenferro's `dot_general_into`, so this probe lives here. The closest prior
threadteam-rs#154 probe is `data/probes/p431.1-154-30abd4f3` in
`tensor4all/tlinalg-benchmark` (PR #80), whose probe/scripts this directory
reuses (same 20-column TSV row format and ABBA cell structure), extended with
the new `narrow` and `dot` modes.

## Cells

One build job builds both arms. Four cell jobs, one per kind, each ABBA
(A B B A) 3 rounds, class B:

- **qr**: colmat QR 256 (f64) with gaps 0, 1, 5 and 20 ms, at 8 and 16
  threads, 25 launches per arm run (first = index 0, later = index >= 1).
- **gemm**: blocked f64 GEMM (`benches/pin_once.rs` kernel) of 64, 128, 256,
  512, 1024 and 2048 at 2, 4 and 8 threads, gap 0 (launches 201/201/61/61/21/9).
- **narrow**: narrow team scopes (width 2, 4, 8) opened often on a wider Team
  (width 16), fresh narrow token per call, empty section, ns/call.
- **dot**: tenferro 0.19.1 `dot_general_read_into` (the engine call behind
  `dot_general_into`) `(400x12)(12x4)` `c64` at 1, 2 and 4 threads, ns/call.

## Host and method

- Host: `EVO-X2` (`AMD Ryzen AI MAX+ 395`), 16 CPUs, SMT off, boost 0,
  governor `performance`, max frequency 3.0 GHz; Slurm partition `perf`,
  `--exclusive`, `-N 1 -n 1 -c 16`, `--mem=29000M`.
- Class B: build job 30 min (`nice=23000`), cell jobs 15 min (`nice=21500`);
  build gates all cells with `afterok`; cell-to-cell `afterany`.
- Quiet-host idle gate before every ABBA round (worst CPU busy <= 0.05 over
  3 s); `power.py` records governor/boost before and after each job; fsync
  after every cell write.
- Scripts start with `cd "$SLURM_SUBMIT_DIR"`; submit from the work folder
  `~/work/p455.4-157-35bdd415` on evo2.

## Rehearsal on evo (shared host, not authoritative)

Ran before submission on `shinaoka-EVO-X1Pro` (slot affinity CPUs 4-11,
`nproc` 8, boost on) with `TT157_REHEARSE=1`: one reduced run of each cell
kind (`qr`, `gemm`, `narrow`, `dot`) ran to its record file
`rehearsal/cells/{qr,gemm,narrow,dot}.tsv` (264 rows total: qr 96, gemm 144,
narrow 12, dot 12), and `scripts/harvest.py` produced 40 summary rows and 40
round rows. Rehearsal numbers are not results.

## Jobs

Submitted 2027-01-02T11:59:48 JST from `~/work/p455.4-157-35bdd415` on evo2.
Class B: build `nice=23000` (30 min), cells `nice=21500` (15 min).
The queue showed `A-p281.6-small-openblas-8t` (job 10952) running on `EVO-X2`;
`scontrol show job 11143` predicted the build start at 12:53:00 JST.

| job id | name | dependency | time limit | nice | state |
|---:|---|---|---|---:|---|
| 11143 | `B-p455.4-build` | - | 00:30:00 | 23000 | PENDING (Resources) |
| 11144 | `B-p455.4-qr` | `afterok:11143` | 00:15:00 | 21500 | PENDING |
| 11145 | `B-p455.4-gemm` | `afterok:11143,afterany:11144` | 00:15:00 | 21500 | PENDING |
| 11146 | `B-p455.4-narrow` | `afterok:11143,afterany:11145` | 00:15:00 | 21500 | PENDING |
| 11147 | `B-p455.4-dot` | `afterok:11143,afterany:11146` | 00:15:00 | 21500 | PENDING |

Work folder on evo2: `~/work/p455.4-157-35bdd415`.

## Harvest command

From `~/work/p455.4-157-35bdd415` on evo2 after the chain finishes:

```sh
python3 scripts/harvest.py
```

Writes `rows.tsv`, `summary.tsv`, `summary.md` and `rounds.tsv`.
