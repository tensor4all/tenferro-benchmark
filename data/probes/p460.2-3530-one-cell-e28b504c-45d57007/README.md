# p460.2 — single evo2 cell for tenferro-rs#3530 (500x2000x263, 8 threads)

This is the single cell the merge of `tensor4all/tenferro-rs#3530` waits for:
shape `500x2000x263`, `f64` `dot` (fresh output), 8 threads, 7 alternating
launches per arm on `EVO-X2` (evo2). There is no wider table.

## Revisions (full 40-hex)

- **BEFORE (`or_base`):** `e28b504c99660ccd70c4de75fd2aa16b11958847`
  (`redesign/one-route` base; fresh output, `TENFERRO_FIRST_TOUCH_MODE` unset).
- **AFTER (`or_head_touch`):** `45d57007763d0d966a194e937bc7790cb29eaf38`
  (PR #3530 head; fresh output, `TENFERRO_FIRST_TOUCH_MODE=touch`).
- **Harness:** `data/probes/p454.5-firsttouch-ceb49844-45d57007` in
  `tensor4all/tenferro-benchmark`, probe head
  `1c44bf0f3f283a8ecc28bc9d490589b259df9f2b` (merged in PR #761 at
  `cb244fc45465e03a8fa8b38c6212803a073a4579`). The raw row record carries no
  harness revision column; this pin is the repository commit that holds the
  p454.5 probe harness and scripts used by job 11246.

## Cell result

Before/after medians over 7 launches per arm (7 rounds, alternating
`fwd,rev,fwd,rev,fwd,rev,fwd`; 14 raw rows total):

| shape | dtype | threads | before median (ms) | after median (ms) | ratio (after/before) |
|---|---:|---:|---:|---:|---:|
| `500x2000x263` | `f64` | 8 | 0.989 | 1.009 | 1.0202 (+2.02%) |

Per-arm launch medians: `or_base` 0.989 ms (range 0.969–1.007 ms),
`or_head_touch` 1.009 ms (range 0.986–1.021 ms). Output digest was identical
across all 14 rows (`d2951cd740f06858`); page-fault median was 412 for
`or_base` (1.568–1.728/page) and 257 for `or_head_touch` (1.000/page).
This is the same 1 MiB boundary cell (`n=263`) that showed a small overhead at
8 threads in the p454.5 sweep; it is within the 3% gate at +2.02%.

## Host, Job & Provenance

- **Job:** `11246`, `A-p460.2-t3530-500x2000x263-t8`, partition `perf`,
  `--exclusive`, 16 CPUs, 29000M, time limit `00:15:00`, nice `11500`.
  `COMPLETED`, `ExitCode=0:0`, `DerivedExitCode=0:0`; ran 2027-01-02
  20:01:54–20:02:17 JST (11:01:54–11:02:17 UTC) on `EVO-X2`.
- **Host:** `EVO-X2` (evo2; AMD Ryzen AI MAX+ 395 w/ Radeon 8060S), Slurm
  allocation `nproc=16` / `nproc_all=16`, `cpus_allowed_list=0-15`; the 8-thread
  timed process recorded `nproc=8`, `cpus_allowed=0-7` (`taskset -c 0-7`),
  `boost=0`, `governor=performance`, `scaling_max_freq=3000000` (3.0 GHz cap).
  Recorded `mhz_med` per row: `or_base` 2883.1–2919.5 MHz, `or_head_touch`
  2878.0–2927.6 MHz (all rows 2875.6–2927.6 MHz min..max).
- **Idle gate:** 3 s idle gate before every round; all 7 rounds `rc=0`
  (`gate.log`).
- **Binaries (job 11202, reused, no rebuild):** `or_base` bin sha256
  `e5acb55f940ec89610f0c7d92787ac6ec0dd01927950dfc10e61f7263b5a778c`, lock sha256
  `7365934601922c115842b8c48b8d062400a2449c968dbeecf2522c7e2d0e6a64`;
  `or_head` bin sha256
  `cfc30988eb26a8000f40aa87b92d773939196b8b77229bed5695b46c29fe1f66`, lock sha256
  `2e80b98f9cab7659a42fe33a0555dd67d074ecc6270cb04d7a153582ef2faa50`.
  Toolchain: `rustc 1.100.1 (20ddd0171 2026-11-25)`, `cargo 1.100.1 (3acc79c0c 2026-11-05)`.

## Files

- `rows.tsv` — raw 14-row record copied verbatim from
  `~/work/p454.5-firsttouch-ceb49844-45d57007/results/cells-t3530_k1m_t8-11246/rows.tsv`
  on evo2 (header + 14 data rows).
- `meta.txt`, `gate.log`, `cell.11246.log` — cell metadata, idle-gate log and
  sanitized Slurm cell log copied from the same run folder.
