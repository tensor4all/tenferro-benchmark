# p385.1: tenro-rs#2 gate cases, second run on evo2

Status table for the p385.1 re-run of the tenro-rs#2 (step-0.7) gate cases on
EVO-X2, comparing the two reference programs SIRIUS and Quantum ESPRESSO (QE).

- **Cases:** 15 cases (2 with `fermi-dirac` smearing: `gate-al-fcc`,
  `gate-al-slab`; 13 with `gaussian` smearing, including
  `t0.2-isolated-sr-paw`), smearing width 0.005 Ha, each run through both
  `sirius` and `qe`: 30 result rows.
- **Files:**
  - `cells.tsv` — 15 case rows (`case`, `smearing`, `width_ha`), verbatim
    from the evo2 data folder.
  - `sweep-combined.tsv` — 30 result rows (`smearing`, `combination`,
    `program`, `status`, `exit_status`, `first_error_line`), verbatim from the
    evo2 data folder.
- **Data columns:** `sweep-combined.tsv` carries status/exit only. It has **no
  timing and no energy column**, so SIRIUS vs QE is a pass/fail comparison, not
  a performance or accuracy comparison. All 30 rows are `status=started`,
  `exit_status=0` with an empty `first_error_line`.
- **tenro-rs revision:** harness base `349eb730c7aa98beb6819b4c9ee8ba13cd857a14`
  (shinaoka/tenro-rs main, full 40-hex from `harness/COMMIT`). The evo2 harness
  is a copy of that revision with a minimal local extension for the five
  step-0.7 gate geometries and per-case `threads`/`timeout_seconds` overrides
  (`gate-si-large-gamma`: 16 threads, 900 s timeout); the extension is not
  pushed to tenro-rs and the 64 original calculations produce byte-identical
  inputs.
- **Harness:** `scripts/run-reference-sweep.py` (tenro-rs at
  `349eb730c7aa98beb6819b4c9ee8ba13cd857a14`, plus the local extension noted
  above).
- **Host:** EVO-X2.
- **Date:** jobs submitted 2026-12-30T20:39; data recorded 2026-12-31.
- **Slurm jobs on evo2:** `10153` (`fermi-dirac`: `gate-al-fcc`,
  `gate-al-slab`) and `10154` (`gaussian`: the other 13 cases, dependency
  `afterany:10153`).
