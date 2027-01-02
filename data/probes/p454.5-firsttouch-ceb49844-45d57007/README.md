# p454.5 — evo2 first-touch hero, controls, and 4T/8T/16T sweep for tenferro-rs#3529 / #3530

Controlled evo2 evaluation of contraction fresh-output parallel first-touch for
`tensor4all/tenferro-rs` PR #3529 (`ceb49844`) and PR #3530 (`45d57007`), each
measured against its base — #3529 against its merge base with `main`
(`c8a999c2`), #3530 against `redesign/one-route` (`e28b504c`).

## Revisions (full 40-hex)

| label | revision | role |
|---|---|---|
| `main_base` | `c8a999c25640421fcde013d720c242c5d0d6b6fd` | PR #3529 merge base (`git merge-base main ceb49844`) |
| `main_head` | `ceb498444097f5a8b0bc3e494ea614bfcddf5666` | PR #3529 head |
| `or_base` | `e28b504c99660ccd70c4de75fd2aa16b11958847` | PR #3530 base (`redesign/one-route`) |
| `or_head` | `45d57007763d0d966a194e937bc7790cb29eaf38` | PR #3530 head |

`main` tip at fetch time was `fe8ea54f` (PR #3529's displayed base), while the
merge base with the PR head is `c8a999c2`; the base arm uses the merge base as
ordered.

### Built Binaries & Lockfiles (Job `11202` on `EVO-X2`)

Built from scratch on `EVO-X2` with `rustc 1.100.1 (20ddd0171 2026-11-25)` /
`cargo 1.100.1 (3acc79c0c 2026-11-05)` (`logs/build.meta.txt`,
`logs/build.11202.log`). Exact lockfiles are archived in `locks/Cargo.*.lock`
and hashes in `binaries_sha256.tsv`. No binaries are committed.

| build label | `bin_sha256` | `lock_sha256` |
|---|---|---|
| `main_base` | `4fbb3450936571d0a93e5b9bd22176814db5fd79376a09762865b2a1f787d246` | `d1fcffbda04d5984a8c3bc9bd685b503ab79bae55242c722b88ca1980d53bba4` |
| `main_head` | `b58dddd8d234826e8ff0df201adaf31325fcab912f5cbef36d975089f78ea930` | `69f8b9e8c534f77f5d2572d13fe156631650ad53751a27d1802fce02b5a92306` |
| `or_base` | `e5acb55f940ec89610f0c7d92787ac6ec0dd01927950dfc10e61f7263b5a778c` | `7365934601922c115842b8c48b8d062400a2449c968dbeecf2522c7e2d0e6a64` |
| `or_head` | `cfc30988eb26a8000f40aa87b92d773939196b8b77229bed5695b46c29fe1f66` | `2e80b98f9cab7659a42fe33a0555dd67d074ecc6270cb04d7a153582ef2faa50` |

## Host, Jobs & Audit Summary

- **Host:** `EVO-X2` (AMD Ryzen AI MAX+ 395 w/ Radeon 8060S, 16 CPUs allocated),
  Slurm partition `perf`, `--exclusive`, 29000M RAM, `boost=0`,
  `governor=performance`, `scaling_max_freq=3000000` (3.0 GHz cap), verified
  before and after every job (`results/cells-*/meta.txt`, `logs/*.log`).
- **Idle gate:** 3 s idle gate before every round (`92/92` gates passed with
  `rc=0`, recorded in `results/cells-*/gate.log`).
- **Completeness:** **812 raw rows** across all 7 cell jobs (`results/rows.tsv`
  and `results/cells-*/rows.tsv`) -> **192 summary groups**
  (`results/summary.tsv`, `results/summary.md`):
  - `11203` (`hero`, 16T): 4 rounds ABBA (`fwd, rev, rev, fwd`) × 6 arms × 2 PRs = **48 rows**
  - `11204` (`controls`, 16T): 3 rounds alternating (`fwd, rev, fwd`) × (3 arms × 2 shapes `k64/k65` + 4 arms × 1 shape `add`) × 2 PRs = **60 rows**
  - `11205` (`sweep`, 16T): 3 rounds alternating (`fwd, rev, fwd`) × 3 arms × 7 shapes × 2 PRs = **126 rows**
  - `11206` (`serial`, 1T): 3 rounds alternating (`fwd, rev, fwd`) × 3 arms × 1 shape × 2 PRs = **18 rows**
  - `11220` (`sweep_4t8t`, 4T & 8T): 5 rounds alternating (`fwd, rev, fwd, rev, fwd`) × 3 arms × 7 shapes × 2 PRs × 2 thread counts = **420 rows**
  - `11221` (`k65_4t8t`, 4T & 8T): 5 rounds alternating (`fwd, rev, fwd, rev, fwd`) × 3 arms × 1 shape × 2 PRs × 2 thread counts = **60 rows**
  - `11222` (`add_4t8t`, 4T & 8T): 5 rounds alternating (`fwd, rev, fwd, rev, fwd`) × 4 arms × 1 shape × 2 PRs × 2 thread counts = **80 rows**
- **Correctness & digest agreement:** All 812 rows have finite, strictly positive
  elapsed time (`elapsed_ms` `0.961–1734.222 ms`) and throughput (`gflops`
  `1.64–1228.56`), and non-negative page-fault counts (`minflt == ru_minflt >= 0`,
  with `34/34` `kept` output rows legitimately recording `0` minor faults and all
  `778/778` `fresh` rows `> 0`). Every `(op, shape)` has **1 unique 64-bit output
  digest** across all 4 revisions (`main_base`, `main_head`, `or_base`,
  `or_head`), all modes (`fresh`/`kept`, `unset`/`off`/`touch`), and all thread
  counts (`1T/4T/8T/16T`) (`0` digest mismatches). These rows establish exact
  bit-level output digest agreement across arms, but do not record numerical
  residuals or independently establish finiteness of every output element.
- **Per-row host/clock provenance:** `host=EVO-X2`, `governor=performance`,
  `boost=0` on `812/812` rows; exact `(nproc, cpus_allowed)` per thread count:
  `1T -> (1, 0)`, `4T -> (4, 0-3)`, `8T -> (8, 0-7)`, `16T -> (16, 0-15)`.
  `mhz_max` is `2866.8–3011.4 MHz` across all 812 rows (`2959.9–3009.0 MHz` on
  all `361` rows where `mhz_med == 2000.0`; the overall maximum `3011.4 MHz`
  occurs at `mhz_med = 3009.2 MHz`). Note: the harness samples
  `scaling_cur_freq` *after* the single-threaded 64-bit output digest scan and
  `drop(out_opt)` (`munmap`), so for large outputs (`>= 256 MiB`, `404` rows)
  idle worker CPUs commonly drop to `2000.0 MHz` (`mhz_med = 2000.0` on
  `361/404` rows, while `43/404` remain at `2966.2–3001.7 MHz`), with the
  active CPU staying near `3.0 GHz` (`mhz_max` `2959.9–3009.0 MHz` on those
  `361` rows).

### Slurm Jobs (`jobs.tsv`)

| job id | name | cell | dependency | time limit | nice | state | exit | runtime |
|---:|---|---|---|---:|---:|---|---|---:|
| 11202 | `A-p454.5-build` | build (all 4) | `-` | 00:40:00 | 14000 | COMPLETED | `0:0` | `18m08s` |
| 11203 | `A-p454.5-hero` | hero (16T) | `afterok:11202` | 00:15:00 | 11500 | COMPLETED | `0:0` | `2m43s` |
| 11204 | `A-p454.5-controls` | controls (16T) | `afterok:11202,afterany:11203` | 00:15:00 | 11500 | COMPLETED | `0:0` | `1m26s` |
| 11205 | `A-p454.5-sweep` | sweep (16T) | `afterok:11202,afterany:11204` | 00:15:00 | 11500 | COMPLETED | `0:0` | `1m39s` |
| 11206 | `A-p454.5-serial` | serial (1T) | `afterok:11202,afterany:11205` | 00:15:00 | 11500 | COMPLETED | `0:0` | `1m22s` |
| 11220 | `A-p454.5-sweep48` | sweep (4T/8T) | `afterany:11208` | 00:25:00 | 12500 | COMPLETED | `0:0` | `6m54s` |
| 11221 | `A-p454.5-k6548` | k65 (4T/8T) | `afterany:11220` | 00:15:00 | 11500 | COMPLETED | `0:0` | `1m37s` |
| 11222 | `A-p454.5-add48` | add (4T/8T) | `afterany:11221` | 00:15:00 | 11500 | COMPLETED | `0:0` | `2m25s` |

## Results Table (Before vs After, Both PRs)

`Ratio = After med / Before med` (`< 1.000x` is faster). `Page faults` reports
median `/proc/self/stat` `minflt` (identical to `ru_minflt` on all rows) and
`minflt_per_page`. Every shape produced a single identical 64-bit output digest
across all revisions, modes, and thread counts (`0 err`). For the sweep rows,
`head MODE=off` ratio vs `base` is shown in parentheses in the `Arm` column
(full 192-row per-arm medians and min..max ranges are in `results/summary.tsv`
and `results/summary.md`).

| Case | PR | Shape | T | n | Arm | Before med (ms) | After med (ms) | Ratio | Page faults (before -> after; flt/pg) | Digest / error |
| --- | --- | --- | ---: | ---: | --- | ---: | ---: | ---: | --- | --- |
| hero | #3529 | `500x2000x250000` | 16 | 4 | base | 814.642 | 814.642 | 1.000x | 1,138,577 (4.663/pg) | `c2f60821b74822bf` (0 err) |
| hero | #3529 | `500x2000x250000` | 16 | 4 | head MODE=off | 814.642 | 814.584 | 1.000x | 1,138,577 (4.663) -> 1,137,153 (4.658/pg) | `c2f60821b74822bf` (0 err) |
| hero | #3529 | `500x2000x250000` | 16 | 4 | head MODE=touch | 814.642 | 429.129 | 0.527x | 1,138,577 (4.663) -> 244,141 (1.000/pg) | `c2f60821b74822bf` (0 err) |
| hero | #3529 | `500x2000x250000` | 16 | 4 | head kept | 814.642 | 408.918 | 0.502x | 1,138,577 (4.663) -> 0 (0.000/pg) | `c2f60821b74822bf` (0 err) |
| hero A/A | #3529 | `500x2000x250000` | 16 | 4 | aa2 vs aa1 (touch) | 428.869 | 428.981 | 1.000x | 244,141 (1.000) -> 244,141 (1.000/pg) | `c2f60821b74822bf` (0 err) |
| hero | #3530 | `500x2000x250000` | 16 | 4 | base | 817.448 | 817.448 | 1.000x | 1,139,579 (4.668/pg) | `c2f60821b74822bf` (0 err) |
| hero | #3530 | `500x2000x250000` | 16 | 4 | head MODE=off | 817.448 | 820.177 | 1.003x | 1,139,579 (4.668) -> 1,140,746 (4.672/pg) | `c2f60821b74822bf` (0 err) |
| hero | #3530 | `500x2000x250000` | 16 | 4 | head MODE=touch | 817.448 | 426.908 | 0.522x | 1,139,579 (4.668) -> 244,141 (1.000/pg) | `c2f60821b74822bf` (0 err) |
| hero | #3530 | `500x2000x250000` | 16 | 4 | head kept | 817.448 | 407.286 | 0.498x | 1,139,579 (4.668) -> 0 (0.000/pg) | `c2f60821b74822bf` (0 err) |
| hero A/A | #3530 | `500x2000x250000` | 16 | 4 | aa2 vs aa1 (touch) | 426.863 | 427.183 | 1.001x | 244,141 (1.000) -> 244,141 (1.000/pg) | `c2f60821b74822bf` (0 err) |
| ctrl k64 | #3529 | `500x64x250000` | 16 | 3 | head MODE=off | 58.892 | 59.725 | 1.014x | 244,155 (1.000) -> 244,155 (1.000/pg) | `80d6f746375bebad` (0 err) |
| ctrl k64 | #3529 | `500x64x250000` | 16 | 3 | head MODE=touch | 58.892 | 60.083 | 1.020x | 244,155 (1.000) -> 244,155 (1.000/pg) | `80d6f746375bebad` (0 err) |
| ctrl k64 | #3530 | `500x64x250000` | 16 | 3 | head MODE=off | 58.823 | 58.945 | 1.002x | 244,160 (1.000) -> 244,159 (1.000/pg) | `80d6f746375bebad` (0 err) |
| ctrl k64 | #3530 | `500x64x250000` | 16 | 3 | head MODE=touch | 58.823 | 58.527 | 0.995x | 244,160 (1.000) -> 244,153 (1.000/pg) | `80d6f746375bebad` (0 err) |
| ctrl k65 | #3529 | `500x65x250000` | 16 | 3 | head MODE=off | 541.500 | 554.319 | 1.024x | 1,262,207 (5.170) -> 1,263,098 (5.174/pg) | `ba89bbda3ebc7c86` (0 err) |
| ctrl k65 | #3529 | `500x65x250000` | 16 | 3 | head MODE=touch | 541.500 | 44.388 | 0.082x | 1,262,207 (5.170) -> 244,141 (1.000/pg) | `ba89bbda3ebc7c86` (0 err) |
| ctrl k65 | #3530 | `500x65x250000` | 16 | 3 | head MODE=off | 531.891 | 532.968 | 1.002x | 1,263,271 (5.174) -> 1,262,768 (5.172/pg) | `ba89bbda3ebc7c86` (0 err) |
| ctrl k65 | #3530 | `500x65x250000` | 16 | 3 | head MODE=touch | 531.891 | 42.542 | 0.080x | 1,263,271 (5.174) -> 244,141 (1.000/pg) | `ba89bbda3ebc7c86` (0 err) |
| ctrl add | #3529 | `500x250000 (add)` | 16 | 3 | head MODE=off | 33.389 | 33.524 | 1.004x | 244,141 (1.000) -> 244,141 (1.000/pg) | `6ec028f19348e067` (0 err) |
| ctrl add | #3529 | `500x250000 (add)` | 16 | 3 | head MODE=touch | 33.389 | 33.876 | 1.015x | 244,141 (1.000) -> 244,141 (1.000/pg) | `6ec028f19348e067` (0 err) |
| ctrl add | #3529 | `500x250000 (add)` | 16 | 3 | head kept | 33.389 | 26.137 | 0.783x | 244,141 (1.000) -> 0 (0.000/pg) | `6ec028f19348e067` (0 err) |
| ctrl add | #3530 | `500x250000 (add)` | 16 | 3 | head MODE=off | 32.825 | 32.907 | 1.002x | 244,141 (1.000) -> 244,141 (1.000/pg) | `6ec028f19348e067` (0 err) |
| ctrl add | #3530 | `500x250000 (add)` | 16 | 3 | head MODE=touch | 32.825 | 33.576 | 1.023x | 244,141 (1.000) -> 244,141 (1.000/pg) | `6ec028f19348e067` (0 err) |
| ctrl add | #3530 | `500x250000 (add)` | 16 | 3 | head kept | 32.825 | 26.165 | 0.797x | 244,141 (1.000) -> 0 (0.000/pg) | `6ec028f19348e067` (0 err) |
| ctrl k65 | #3529 | `500x65x250000` | 8 | 5 | head MODE=off | 210.866 | 208.306 | 0.988x | 883,219 (3.618) -> 881,000 (3.609/pg) | `ba89bbda3ebc7c86` (0 err) |
| ctrl k65 | #3529 | `500x65x250000` | 8 | 5 | head MODE=touch | 210.866 | 58.572 | 0.278x | 883,219 (3.618) -> 244,141 (1.000/pg) | `ba89bbda3ebc7c86` (0 err) |
| ctrl k65 | #3530 | `500x65x250000` | 8 | 5 | head MODE=off | 208.872 | 211.124 | 1.011x | 882,388 (3.614) -> 885,556 (3.627/pg) | `ba89bbda3ebc7c86` (0 err) |
| ctrl k65 | #3530 | `500x65x250000` | 8 | 5 | head MODE=touch | 208.872 | 58.628 | 0.281x | 882,388 (3.614) -> 244,141 (1.000/pg) | `ba89bbda3ebc7c86` (0 err) |
| ctrl k65 | #3529 | `500x65x250000` | 4 | 5 | head MODE=off | 229.566 | 231.183 | 1.007x | 807,914 (3.309) -> 812,862 (3.329/pg) | `ba89bbda3ebc7c86` (0 err) |
| ctrl k65 | #3529 | `500x65x250000` | 4 | 5 | head MODE=touch | 229.566 | 108.170 | 0.471x | 807,914 (3.309) -> 244,141 (1.000/pg) | `ba89bbda3ebc7c86` (0 err) |
| ctrl k65 | #3530 | `500x65x250000` | 4 | 5 | head MODE=off | 228.275 | 226.702 | 0.993x | 806,878 (3.305) -> 799,298 (3.274/pg) | `ba89bbda3ebc7c86` (0 err) |
| ctrl k65 | #3530 | `500x65x250000` | 4 | 5 | head MODE=touch | 228.275 | 107.649 | 0.472x | 806,878 (3.305) -> 244,141 (1.000/pg) | `ba89bbda3ebc7c86` (0 err) |
| ctrl add | #3529 | `500x250000 (add)` | 8 | 5 | head MODE=off | 60.186 | 60.307 | 1.002x | 244,141 (1.000) -> 244,141 (1.000/pg) | `6ec028f19348e067` (0 err) |
| ctrl add | #3529 | `500x250000 (add)` | 8 | 5 | head MODE=touch | 60.186 | 60.158 | 1.000x | 244,141 (1.000) -> 244,141 (1.000/pg) | `6ec028f19348e067` (0 err) |
| ctrl add | #3529 | `500x250000 (add)` | 8 | 5 | head kept | 60.186 | 50.133 | 0.833x | 244,141 (1.000) -> 0 (0.000/pg) | `6ec028f19348e067` (0 err) |
| ctrl add | #3530 | `500x250000 (add)` | 8 | 5 | head MODE=off | 60.075 | 60.245 | 1.003x | 244,141 (1.000) -> 244,141 (1.000/pg) | `6ec028f19348e067` (0 err) |
| ctrl add | #3530 | `500x250000 (add)` | 8 | 5 | head MODE=touch | 60.075 | 60.257 | 1.003x | 244,141 (1.000) -> 244,141 (1.000/pg) | `6ec028f19348e067` (0 err) |
| ctrl add | #3530 | `500x250000 (add)` | 8 | 5 | head kept | 60.075 | 50.099 | 0.834x | 244,141 (1.000) -> 0 (0.000/pg) | `6ec028f19348e067` (0 err) |
| ctrl add | #3529 | `500x250000 (add)` | 4 | 5 | head MODE=off | 75.061 | 75.075 | 1.000x | 244,141 (1.000) -> 244,141 (1.000/pg) | `6ec028f19348e067` (0 err) |
| ctrl add | #3529 | `500x250000 (add)` | 4 | 5 | head MODE=touch | 75.061 | 74.906 | 0.998x | 244,141 (1.000) -> 244,141 (1.000/pg) | `6ec028f19348e067` (0 err) |
| ctrl add | #3529 | `500x250000 (add)` | 4 | 5 | head kept | 75.061 | 50.467 | 0.672x | 244,141 (1.000) -> 0 (0.000/pg) | `6ec028f19348e067` (0 err) |
| ctrl add | #3530 | `500x250000 (add)` | 4 | 5 | head MODE=off | 74.916 | 75.081 | 1.002x | 244,141 (1.000) -> 244,141 (1.000/pg) | `6ec028f19348e067` (0 err) |
| ctrl add | #3530 | `500x250000 (add)` | 4 | 5 | head MODE=touch | 74.916 | 75.109 | 1.003x | 244,141 (1.000) -> 244,141 (1.000/pg) | `6ec028f19348e067` (0 err) |
| ctrl add | #3530 | `500x250000 (add)` | 4 | 5 | head kept | 74.916 | 50.609 | 0.676x | 244,141 (1.000) -> 0 (0.000/pg) | `6ec028f19348e067` (0 err) |
| sweep (<1 MiB) | #3529 | `500x2000x262` | 16 | 3 | head touch (off 1.019x) | 1.784 | 1.820 | 1.020x | 821 (3.207) -> 800 (3.125/pg) | `e0d11c5924b02157` (0 err) |
| sweep (<1 MiB) | #3530 | `500x2000x262` | 16 | 3 | head touch (off 1.015x) | 1.812 | 1.827 | 1.008x | 816 (3.188) -> 836 (3.266/pg) | `e0d11c5924b02157` (0 err) |
| sweep (1 MiB) | #3529 | `500x2000x263` | 16 | 3 | head touch (off 1.001x) | 1.818 | 1.648 | 0.906x | 797 (3.101) -> 257 (1.000/pg) | `d2951cd740f06858` (0 err) |
| sweep (1 MiB) | #3530 | `500x2000x263` | 16 | 3 | head touch (off 1.026x) | 1.757 | 1.689 | 0.961x | 833 (3.241) -> 257 (1.000/pg) | `d2951cd740f06858` (0 err) |
| sweep (4 MiB) | #3529 | `500x2000x1049` | 16 | 3 | head touch (off 1.014x) | 4.376 | 2.997 | 0.685x | 4,563 (4.452) -> 1,025 (1.000/pg) | `4aeb15baa0f866bb` (0 err) |
| sweep (4 MiB) | #3530 | `500x2000x1049` | 16 | 3 | head touch (off 0.986x) | 4.312 | 2.929 | 0.679x | 4,446 (4.338) -> 1,025 (1.000/pg) | `4aeb15baa0f866bb` (0 err) |
| sweep (16 MiB) | #3529 | `500x2000x4195` | 16 | 3 | head touch (off 0.999x) | 14.625 | 8.309 | 0.568x | 18,913 (4.616) -> 4,097 (1.000/pg) | `dd780b6deb708f6a` (0 err) |
| sweep (16 MiB) | #3530 | `500x2000x4195` | 16 | 3 | head touch (off 1.000x) | 14.564 | 8.206 | 0.563x | 18,966 (4.629) -> 4,097 (1.000/pg) | `dd780b6deb708f6a` (0 err) |
| sweep (64 MiB) | #3529 | `500x2000x16778` | 16 | 3 | head touch (off 0.988x) | 55.773 | 30.276 | 0.543x | 75,841 (4.629) -> 16,385 (1.000/pg) | `c0a6c1c6a8d5401d` (0 err) |
| sweep (64 MiB) | #3530 | `500x2000x16778` | 16 | 3 | head touch (off 0.997x) | 55.683 | 30.505 | 0.548x | 76,162 (4.648) -> 16,385 (1.000/pg) | `c0a6c1c6a8d5401d` (0 err) |
| sweep (256 MiB) | #3529 | `500x2000x67109` | 16 | 3 | head touch (off 1.008x) | 216.237 | 117.217 | 0.542x | 304,367 (4.644) -> 65,537 (1.000/pg) | `8e18e824e5762fb7` (0 err) |
| sweep (256 MiB) | #3530 | `500x2000x67109` | 16 | 3 | head touch (off 1.006x) | 217.211 | 116.238 | 0.535x | 304,260 (4.643) -> 65,537 (1.000/pg) | `8e18e824e5762fb7` (0 err) |
| sweep (1024 MiB) | #3529 | `500x2000x268436` | 16 | 3 | head touch (off 1.015x) | 876.375 | 459.903 | 0.525x | 1,219,328 (4.651) -> 262,145 (1.000/pg) | `d9ff763a92705fc0` (0 err) |
| sweep (1024 MiB) | #3530 | `500x2000x268436` | 16 | 3 | head touch (off 1.013x) | 880.279 | 457.790 | 0.520x | 1,225,623 (4.675) -> 262,145 (1.000/pg) | `d9ff763a92705fc0` (0 err) |
| sweep (<1 MiB) | #3529 | `500x2000x262` | 8 | 5 | head touch (off 0.993x) | 0.990 | 0.984 | 0.994x | 413 (1.613) -> 395 (1.543/pg) | `e0d11c5924b02157` (0 err) |
| sweep (<1 MiB) | #3530 | `500x2000x262` | 8 | 5 | head touch (off 0.985x) | 0.995 | 0.986 | 0.991x | 403 (1.574) -> 420 (1.641/pg) | `e0d11c5924b02157` (0 err) |
| sweep (1 MiB) | #3529 | `500x2000x263` | 8 | 5 | head touch (off 1.000x) | 0.978 | 0.999 | 1.021x | 408 (1.588) -> 257 (1.000/pg) | `d2951cd740f06858` (0 err) |
| sweep (1 MiB) | #3530 | `500x2000x263` | 8 | 5 | head touch (off 0.990x) | 0.975 | 1.009 | 1.035x | 406 (1.580) -> 257 (1.000/pg) | `d2951cd740f06858` (0 err) |
| sweep (4 MiB) | #3529 | `500x2000x1049` | 8 | 5 | head touch (off 0.998x) | 3.475 | 3.432 | 0.988x | 1,713 (1.671) -> 1,025 (1.000/pg) | `4aeb15baa0f866bb` (0 err) |
| sweep (4 MiB) | #3530 | `500x2000x1049` | 8 | 5 | head touch (off 0.995x) | 3.472 | 3.396 | 0.978x | 1,721 (1.679) -> 1,025 (1.000/pg) | `4aeb15baa0f866bb` (0 err) |
| sweep (16 MiB) | #3529 | `500x2000x4195` | 8 | 5 | head touch (off 1.004x) | 13.903 | 13.703 | 0.986x | 7,190 (1.755) -> 4,097 (1.000/pg) | `dd780b6deb708f6a` (0 err) |
| sweep (16 MiB) | #3530 | `500x2000x4195` | 8 | 5 | head touch (off 0.995x) | 14.036 | 13.638 | 0.972x | 7,199 (1.757) -> 4,097 (1.000/pg) | `dd780b6deb708f6a` (0 err) |
| sweep (64 MiB) | #3529 | `500x2000x16778` | 8 | 5 | head touch (off 1.003x) | 55.088 | 53.775 | 0.976x | 28,623 (1.747) -> 16,385 (1.000/pg) | `c0a6c1c6a8d5401d` (0 err) |
| sweep (64 MiB) | #3530 | `500x2000x16778` | 8 | 5 | head touch (off 0.999x) | 55.421 | 54.151 | 0.977x | 28,605 (1.746) -> 16,385 (1.000/pg) | `c0a6c1c6a8d5401d` (0 err) |
| sweep (256 MiB) | #3529 | `500x2000x67109` | 8 | 5 | head touch (off 1.005x) | 218.510 | 214.230 | 0.980x | 114,457 (1.746) -> 65,537 (1.000/pg) | `8e18e824e5762fb7` (0 err) |
| sweep (256 MiB) | #3530 | `500x2000x67109` | 8 | 5 | head touch (off 0.999x) | 220.269 | 214.376 | 0.973x | 114,504 (1.747) -> 65,537 (1.000/pg) | `8e18e824e5762fb7` (0 err) |
| sweep (1024 MiB) | #3529 | `500x2000x268436` | 8 | 5 | head touch (off 1.006x) | 868.533 | 848.175 | 0.977x | 452,998 (1.728) -> 262,145 (1.000/pg) | `d9ff763a92705fc0` (0 err) |
| sweep (1024 MiB) | #3530 | `500x2000x268436` | 8 | 5 | head touch (off 0.999x) | 876.525 | 850.593 | 0.970x | 455,589 (1.738) -> 262,145 (1.000/pg) | `d9ff763a92705fc0` (0 err) |
| sweep (<1 MiB) | #3529 | `500x2000x262` | 4 | 5 | head touch (off 0.991x) | 1.764 | 1.753 | 0.994x | 517 (2.020) -> 512 (2.000/pg) | `e0d11c5924b02157` (0 err) |
| sweep (<1 MiB) | #3530 | `500x2000x262` | 4 | 5 | head touch (off 0.999x) | 1.744 | 1.745 | 1.001x | 489 (1.910) -> 511 (1.996/pg) | `e0d11c5924b02157` (0 err) |
| sweep (1 MiB) | #3529 | `500x2000x263` | 4 | 5 | head touch (off 1.001x) | 1.740 | 1.700 | 0.977x | 503 (1.957) -> 257 (1.000/pg) | `d2951cd740f06858` (0 err) |
| sweep (1 MiB) | #3530 | `500x2000x263` | 4 | 5 | head touch (off 0.999x) | 1.734 | 1.706 | 0.984x | 502 (1.953) -> 257 (1.000/pg) | `d2951cd740f06858` (0 err) |
| sweep (4 MiB) | #3529 | `500x2000x1049` | 4 | 5 | head touch (off 1.000x) | 6.603 | 6.426 | 0.973x | 1,947 (1.900) -> 1,025 (1.000/pg) | `4aeb15baa0f866bb` (0 err) |
| sweep (4 MiB) | #3530 | `500x2000x1049` | 4 | 5 | head touch (off 0.999x) | 6.571 | 6.411 | 0.976x | 1,963 (1.915) -> 1,025 (1.000/pg) | `4aeb15baa0f866bb` (0 err) |
| sweep (16 MiB) | #3529 | `500x2000x4195` | 4 | 5 | head touch (off 1.005x) | 27.092 | 26.291 | 0.970x | 8,670 (2.116) -> 4,097 (1.000/pg) | `dd780b6deb708f6a` (0 err) |
| sweep (16 MiB) | #3530 | `500x2000x4195` | 4 | 5 | head touch (off 0.998x) | 27.310 | 26.291 | 0.963x | 8,879 (2.167) -> 4,097 (1.000/pg) | `dd780b6deb708f6a` (0 err) |
| sweep (64 MiB) | #3529 | `500x2000x16778` | 4 | 5 | head touch (off 1.004x) | 108.545 | 105.005 | 0.967x | 35,123 (2.144) -> 16,385 (1.000/pg) | `c0a6c1c6a8d5401d` (0 err) |
| sweep (64 MiB) | #3530 | `500x2000x16778` | 4 | 5 | head touch (off 1.000x) | 109.107 | 104.883 | 0.961x | 35,733 (2.181) -> 16,385 (1.000/pg) | `c0a6c1c6a8d5401d` (0 err) |
| sweep (256 MiB) | #3529 | `500x2000x67109` | 4 | 5 | head touch (off 1.005x) | 432.097 | 417.291 | 0.966x | 140,874 (2.150) -> 65,537 (1.000/pg) | `8e18e824e5762fb7` (0 err) |
| sweep (256 MiB) | #3530 | `500x2000x67109` | 4 | 5 | head touch (off 0.998x) | 434.926 | 417.432 | 0.960x | 142,348 (2.172) -> 65,537 (1.000/pg) | `8e18e824e5762fb7` (0 err) |
| sweep (1024 MiB) | #3529 | `500x2000x268436` | 4 | 5 | head touch (off 1.005x) | 1720.964 | 1665.116 | 0.968x | 552,624 (2.108) -> 262,145 (1.000/pg) | `d9ff763a92705fc0` (0 err) |
| sweep (1024 MiB) | #3530 | `500x2000x268436` | 4 | 5 | head touch (off 1.000x) | 1730.895 | 1664.334 | 0.962x | 556,458 (2.123) -> 262,145 (1.000/pg) | `d9ff763a92705fc0` (0 err) |
| serial 1T | #3529 | `500x2000x62500` | 1 | 3 | head MODE=off | 1530.685 | 1518.704 | 0.992x | 61,038 (1.000) -> 61,038 (1.000/pg) | `f828e6c0a19337e3` (0 err) |
| serial 1T | #3529 | `500x2000x62500` | 1 | 3 | head MODE=touch | 1530.685 | 1522.145 | 0.994x | 61,038 (1.000) -> 61,038 (1.000/pg) | `f828e6c0a19337e3` (0 err) |
| serial 1T | #3530 | `500x2000x62500` | 1 | 3 | head MODE=off | 1527.451 | 1532.017 | 1.003x | 61,038 (1.000) -> 61,038 (1.000/pg) | `f828e6c0a19337e3` (0 err) |
| serial 1T | #3530 | `500x2000x62500` | 1 | 3 | head MODE=touch | 1527.451 | 1530.649 | 1.002x | 61,038 (1.000) -> 61,038 (1.000/pg) | `f828e6c0a19337e3` (0 err) |

## Key Findings

- **Hero 16T (`500x2000x250000`, 1 GB fresh output):** Both PRs cut runtime nearly
  in half — **0.527x** (`814.6 -> 429.1 ms`, 1.90x speedup) on #3529 and
  **0.522x** (`817.4 -> 426.9 ms`, 1.91x speedup) on #3530 — dropping minor page
  faults from `4.66–4.67/page` (`~1.14M`) to `1.000/page` (`244,141`), within
  `~5%` of pre-touched `kept` output (`408.9 ms` / `407.3 ms`). `MODE=off`
  matches `base` (`1.000x` / `1.003x`), and A/A noise is `< 0.1%` (`1.000x` /
  `1.001x`).
- **Depth gate (`k=64` vs `k=65`):** `500x64x250000` (16T) stays at `1.000`
  faults/page and neutral runtime (`1.020x` / `0.995x`). `500x65x250000` drops
  from `5.17/page` (16T), `3.62/page` (8T), and `3.31/page` (4T) to `1.000/page`,
  giving **0.082x / 0.080x** (12.2x–12.5x faster) at 16T, **0.278x / 0.281x**
  (3.6x faster) at 8T, and **0.471x / 0.472x** (2.1x faster) at 4T.
- **Size threshold & sweep (`<1 MiB` to `1024 MiB`):** Below 1 MiB (`n=262`),
  first-touch does not fire (faults unchanged, ratio `0.991x–1.020x`). At and
  above 1 MiB (`n >= 263`), faults drop to exactly `1.000/page` across 16T, 8T,
  and 4T: 16T improves from `0.906x/0.961x` (1 MiB) to `0.525x/0.520x` (1024 MiB);
  4T improves across all sizes >= 1 MiB (`0.977x/0.984x` down to `0.968x/0.962x`);
  8T shows a small `+2.1%/+3.5%` overhead right at the 1 MiB boundary (~1.0 ms
  call) and improves cleanly from 4 MiB through 1024 MiB (`0.988x–0.970x`).
- **Non-contraction & serial controls:** Elementwise `add` (`500x250000`) is
  untouched (`1.000/page`, ratio `0.998x–1.023x` across 4T/8T/16T); serial 1T
  (`500x2000x62500`) is untouched (`1.000/page`, ratio `0.994x` / `1.002x`).

## Path fix & Rehearsal (non-authoritative)

- **Path fix (evo2 build job 11195):** Job 11195 failed at `cargo metadata`
  because `harness/<tree>/Cargo.toml` used `../../../src/<tree>/...` (one level
  too high). Corrected to `../../src/<tree>/...` in commit `9e7af679`;
  `scripts/build.sbatch` rehearses `cargo metadata --format-version 1` before
  building.
- **Rehearsal:** Initial 4-cell rehearsal (`rehearsal/{hero,controls,sweep,serial}/`,
  `rehearsal/summary.txt`), idle-gate exclusion check
  (`rehearsal/gate_exclusion_check.sh` / `.log`), and 4T/8T addition rehearsal
  (`rehearsal/addition_4t8t_summary.txt`) ran on the non-authoritative worker
  host (`EVO-X1Pro`, boost on) before submitting evo2 jobs `11202–11206` and
  `11220–11222`.

## Reproducing Summary from Raw Rows

```sh
python3 scripts/harvest.py
```

Reads `results/cells-*/rows.tsv` and regenerates `results/summary.tsv` and
`results/summary.md`.
