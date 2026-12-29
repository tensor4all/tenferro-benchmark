# `83a7384251d3dccba3f863c2c63f8d038e4fce92`: strided-rs#632 acceptance on evo2 (`6fed7949`)

Draft record for `tensor4all/tenferro-benchmark#717` item 1 (strided-rs#632
acceptance on the quiet Zen 5 host, before/after alternating). Measurements
pending.

- **Measured `after` revision (40-hex):** `83a7384251d3dccba3f863c2c63f8d038e4fce92`
  (head of the open draft `tensor4all/tenferro-rs#3342`), built with
  `[patch.crates-io]` on strided-rs main
  `6fed7949cf7d6cb5ecdf5ac0b67f596b2bbd062c` (0.19.5; contains
  strided-rs#634 `8f3ab44ff411ef8fe6523af409f9a3e0c943c105`).
- **Measured `before` revision (40-hex):** `ed618c19c46289567f666af17cdf688dce73d639`
  (`tensor4all/tenferro-rs` `main`; softmax paths identical to `1419c5f5d4814ffb932091fefecb38587fd69167`).
- **Wait on the core lead:** `tenferro-rs#3342` head `83a73842` still resolves
  strided-nn 0.19.3 from crates.io and does not carry strided-rs#634; item 2
  (evo2 re-measure at its head, including the f32 masked cases) waits on the
  core lead to update the PR head onto strided-rs#634.
