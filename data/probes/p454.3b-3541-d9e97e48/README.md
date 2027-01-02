# p454.3b — evo2 before/after rows for tenferro-rs#3541 at d9e97e48 (seven small ops)

Quiet-host evo2 comparison of `tensor4all/tenferro-rs` PR #3541 new head
`d9e97e48e63cd078edb5559aee73a21a3fd71940` (AFTER) against PR #3541 base
`e28b504c99660ccd70c4de75fd2aa16b11958847` (BEFORE; squash of #3539), covering
the seven small-op rows of the seven-row CPU overhead table, 1 thread
(`taskset -c 0`), 5 launches per arm alternating AB in the same cell job.

This is the follow-up to p454.3 (tenferro-benchmark#754, a8374462 vs e28b504c).
The table reports two quantities: the whole call as #754 reported (`ours`/`bare`
on the `bare=plan` row for MatMul 2x2) and the call minus the kernel (the
harness-printed `diff_median_ns`; for MatMul 2x2 from the harness's
`bare=one_item` kernel-only row). Results and the final README are added by the
harvest turn after the evo2 jobs complete.
