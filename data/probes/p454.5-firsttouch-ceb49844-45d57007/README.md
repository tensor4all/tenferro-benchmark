# p454.5 — evo2 first-touch hero and controls for tenferro-rs#3529 / #3530

Owner order 2027-01-02 13:44 item 2: run the contraction hero case and its
controls for `tensor4all/tenferro-rs` PR #3529 (`ceb49844`) and PR #3530
(`45d57007`), each against its base — #3529 against its merge base with `main`
(`c8a999c2`), #3530 against `redesign/one-route` (`e28b504c`).

## Revisions (full 40-hex)

| label | revision | role |
|---|---|---|
| `main_base` | `c8a999c25640421fcde013d720c242c5d0d6b6fd` | PR #3529 merge base (`git merge-base main ceb49844`) |
| `main_head` | `ceb498444097f5a8b0bc3e494ea614bfcddf5666` | PR #3529 head |
| `or_base` | `e28b504c99660ccd70c4de75fd2aa16b11958847` | PR #3530 base (`redesign/one-route`) |
| `or_head` | `45d57007763d0d966a194e937bc7790cb29eaf38` | PR #3530 head |

`main` tip at fetch time was `fe8ea54f` (PR #3529's displayed base), but the
merge base with the PR head is `c8a999c2`; the base arm uses the merge base as
ordered. The PR bodies name the same benchmark shapes and controls.

## Cells

One build job builds the four harness binaries (same `bench_main.rs` /
`bench_oneroute.rs` sources for every arm, linked against the revision's
path crates). Four cell jobs run on evo2 partition `perf`, `--exclusive`,
16 CPUs, 3.0 GHz cap, boost off, governor `performance`, with a 3 s idle gate
before each round and power verification before/after every job:

- **hero**: `500x2000x250000` `f64` `dot_general`, 16T, fresh output.
  Arms per PR: base, head `MODE=off`, head `MODE=touch`, head kept output,
  and an A/A pair (`head_touch` twice). 4 rounds ABBA.
- **controls**: 16T. (a) contraction depth boundary `500x64x250000` vs
  `500x65x250000` (base, head off, head touch), 3 rounds; (b) elementwise
  `add` on `500x250000` output (base, head off, head touch, head kept),
  3 rounds.
- **sweep**: 16T `dot_general` fresh output at the 1 MiB threshold and
  1,4,16,64,256,1024 MiB outputs (`n` rounded up; plus `n=262` below the
  1 MiB threshold), base / head off / head touch, 3 rounds.
- **serial**: 1T `dot_general` fresh `500x2000x62500` (serial exec must not
  touch), base / head off / head touch, 3 rounds.

## Dry run (rehearsal on the evo worker host, not authoritative)

All four cell kinds ran on the worker host (`EVO-X1Pro`, 8 CPUs, boost on;
not evo2) with reduced shapes, 4T (1T for serial) and one round, each to its
record file: `rehearsal/{hero,controls,sweep,serial}/rows.tsv` (48 rows total:
hero 12, controls 20, sweep 6, serial 6). `rehearsal/summary.txt` records the
result. The rehearsal binaries were built locally on the worker host; the evo2
build job rebuilds all four binaries with the revisions' committed Cargo.lock
and records their SHA-256 in `binaries_sha256.tsv`.

## Jobs

Submitted 2027-01-02 15:40 JST from
`~/work/p454.5-firsttouch-ceb49844-45d57007` on evo2. Class A on partition
`perf`, `--exclusive`, 16 CPUs, 29000M, nice = 10000 + 100 × minutes. Build
gates every cell with `afterok`; hero runs first, then controls, sweep, serial
(`afterany` chain). `scontrol show job 11195` gave a predicted start of
16:32:00 JST (queue priority; partition `perf` shared with other jobs).

| job id | name | dependency | time limit | nice | state at submission |
|---:|---|---|---|---:|---|
| 11195 | `A-p454.5-build` | - | 00:40:00 | 14000 | PENDING (Priority) |
| 11196 | `A-p454.5-hero` | `afterok:11195` | 00:15:00 | 11500 | PENDING (Dependency) |
| 11197 | `A-p454.5-controls` | `afterok:11195,afterany:11196` | 00:15:00 | 11500 | PENDING (Dependency) |
| 11198 | `A-p454.5-sweep` | `afterok:11195,afterany:11197` | 00:15:00 | 11500 | PENDING (Dependency) |
| 11199 | `A-p454.5-serial` | `afterok:11195,afterany:11198` | 00:15:00 | 11500 | PENDING (Dependency) |

Estimate: build ~20–30 min, four cells ~10–15 min in total, so completion
~17:15 JST after the 16:32 start. Work folder:
`~/work/p454.5-firsttouch-ceb49844-45d57007` on evo2.

## Harvest

On evo2 from the work folder after the chain completes:

```sh
cd ~/work/p454.5-firsttouch-ceb49844-45d57007
python3 scripts/harvest.py
```

Writes `results/summary.tsv` and `results/summary.md` from
`results/cells-*/rows.tsv`.
