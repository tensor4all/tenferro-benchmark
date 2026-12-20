# evo2 perf attribution of tenferro-rs #3148 (tenferro-benchmark)

**tenferro-rs rev: `52861eea99e507c87c6e1d780b6b3b1df8e39ab2`** (`pins/tenferro-rs.rev`; an ancestor of `main`, 53 commits behind `main` at measurement time; no branch was used).

Measurement job: `tensor4all/tenferro-benchmark` at `f3abfa168c47e0edc53be0a55bf14de92ec7c1f5` (origin/main when submitted).  
Host: evo2 (`EVO-X2`), AMD Ryzen AI MAX+ 395, 16 logical CPUs (SMT off), Rust 1.100.0, perf 7.0.14.  
Policy: Slurm partition `perf` (1 cell = 1 job), governor `performance`, boost `0`, `scaling_max_freq=3000000` on all 16 CPUs (verified before and after every cell).  
Build: `cargo build --locked --offline --release --no-default-features --features native --bin perf_issue_case` with `RUSTFLAGS=-C force-frame-pointers=yes` and `CARGO_PROFILE_RELEASE_DEBUG=2`.  
Perf: `perf record -F 499 --call-graph fp` over the timed N=100 loop, pinned to CPU 0 (1T) or CPUs 0-7 (8T), `perf report --stdio -g none --no-children --full-source-path --sort symbol` and `--sort srcline` / `--sort symbol,srcline`. Shares are self-sample shares; `::<...>` abbreviates generic arguments.

Raw evidence is under the campaign results directory on evo2; the exact path and raw files were not reverified from this worker slot. The checked-in report records jobs 505 (`compute_t8`), 507 (`untracked_t8`), and 509 (`tracked_t8`) at the full revision above; this mapping was checked against Git history (`94d25b40`), not against the live Slurm records or raw artifacts. Recorded layout (`cells/<cell>/{perf.data,perf_symbols.txt,perf_srcline.txt,perf_symbol_srcline.txt,measure_*.json,meta.txt,power_*.txt}`, `run/manifest.tsv`, `run/logs/`). Attempt 1 (jobs 498/499) was cancelled while a `perf report --children` call was spending minutes in `addr2line`; job 504 failed the idle gate (exit 75) because a leftover test `perf script` process was still busy; it was retried as job 510 after stopping that process. The excluded attempts are kept under `cells.attempt1-cancelled/` and `run.attempt1-cancelled/`.

## Measurement rows

Same case and slope convention as the formal `cpu/latency` case (#614): f32 `[2,2]` `exp` chain, slope `(median(N=100) - median(N=10))/90` over 3 alternating rounds per cell (5 warmups, 9 samples, 10 ms target), median [min–max] of the 3 round slopes. `compute` = `forward_direct_vs_inference` (`exp_read`), `untracked` = `forward_eager_untracked` (`constant_from`), `tracked` = `forward_backward_eager_tracked` (`variable_from` + `reduce_sum` + `backward`). Note that the current tracked arm includes backward; #3148 quotes #3082's forward-only tracked slope, so the tracked number is not directly comparable to the old 1.625 µs line.

| tenferro-rs rev | cell | arm | threads | job id | state | walltime | µs/op (median [min–max]) | N=10 ns/chain | N=100 ns/chain | perf samples |
|---|---|---|---:|---:|---|---:|---:|---:|---:|---:|
| `52861eea99e507c87c6e1d780b6b3b1df8e39ab2` | `compute_t1` | `forward_direct_vs_inference` | 1 | 510 | COMPLETED | 00:00:32 | 0.491 [0.480–0.498] | 4879.9 | 48914.7 | 11185 |
| `52861eea99e507c87c6e1d780b6b3b1df8e39ab2` | `compute_t8` | `forward_direct_vs_inference` | 8 | 505 | COMPLETED | 00:01:04 | 0.509 [0.487–0.512] | 4893.2 | 50746.3 | 11195 |
| `52861eea99e507c87c6e1d780b6b3b1df8e39ab2` | `untracked_t1` | `forward_eager_untracked` | 1 | 506 | COMPLETED | 00:00:39 | 0.702 [0.648–0.714] | 6469.6 | 69633.7 | 15168 |
| `52861eea99e507c87c6e1d780b6b3b1df8e39ab2` | `untracked_t8` | `forward_eager_untracked` | 8 | 507 | COMPLETED | 00:00:40 | 0.641 [0.635–0.645] | 6530.9 | 64600.3 | 15399 |
| `52861eea99e507c87c6e1d780b6b3b1df8e39ab2` | `tracked_t1` | `forward_backward_eager_tracked` | 1 | 508 | COMPLETED | 00:00:32 | 3.331 [3.316–3.376] | 43548.7 | 343453.4 | 11720 |
| `52861eea99e507c87c6e1d780b6b3b1df8e39ab2` | `tracked_t8` | `forward_backward_eager_tracked` | 8 | 509 | COMPLETED | 00:00:33 | 3.447 [3.370–3.460] | 44810.2 | 355762.2 | 12040 |

Derived gaps on this pin:

- untracked − compute-only: 1T = 0.702 − 0.491 = **0.211 µs**; 8T = 0.641 − 0.509 = **0.132 µs**.
- tracked − untracked: 1T = 3.331 − 0.702 = **2.629 µs**; 8T = 3.447 − 0.641 = **2.806 µs**.
- 8T − 1T: compute-only = 0.509 − 0.491 = **0.018 µs**; untracked = 0.641 − 0.702 = **-0.061 µs**; tracked = 3.447 − 3.331 = **0.117 µs**.

The short pin `8d22b3dd` is quoted from the evo2 table in tenferro-rs #3148 / #3082 and does not resolve in this repository (404). That table reported untracked − compute-only 0.47 µs, compute-only 8T − 1T 0.28 µs, and tracked − untracked 0.59 µs. On pin `52861eea` the untracked − compute-only gap is 0.211 µs, the compute-only 8T − 1T gap is only +0.018 µs (near noise), and untracked is actually 0.061 µs faster at 8T than 1T. The tracked row is larger here because the maintained `cpu/latency` tracked arm now includes backward (the forward-only diagnostic is not a cell of this run).

## Top symbols per cell

Share = `samples / perf samples` from the measurement row, in percent rounded to 2 decimals; the top-12 share sums therefore match the sample counts (for example job 505: 6511 / 11195 = 58.16%). The gap-attribution section below instead uses perf's raw reported shares, which differ from count-derived shares in the last digits because of perf's own rounded denominator. For example, `nary_op_in_session` in job 506 is 7.20% (1092/15168) in the top-symbol table versus 7.19% in the raw-share gap table.

### `compute_t1` (forward_direct_vs_inference, 1T, job 510)

| share | samples | symbol |
|---:|---:|---|
| 9.42% | 1054 | `tenferro_cpu::analytic::typed_unary_view_tensor_with_pool::<...>` |
| 9.24% | 1033 | `__memmove_avx512_unaligned_erms` |
| 6.46% | 723 | `strided_view::injectivity::interleaved_block` |
| 5.85% | 654 | `tenferro_cpu::analytic::exp_read_with_pool` |
| 5.18% | 579 | `strided_basic::map_view::map_into_uninit_with_kernel::<...>` |
| 4.78% | 535 | `<tenferro_cpu::engine::CpuEngine as tenferro_tensor::backend::TensorAnalytic>::exp_read` |
| 4.38% | 490 | `tenferro_tensor::types::typed::construct::try_typed_tensor_from_vec_col_major::<...>` |
| 3.14% | 351 | `<strided_view::view::StridedViewMut<core::mem::maybe_uninit::MaybeUninit<f32>>>::from_meta` |
| 2.81% | 314 | `<tinyvec::tinyvec::TinyVec<[usize; 8]> as core::iter::traits::collect::FromIterator<usize>>::from_iter::<...>` |
| 2.72% | 304 | `<tenferro_cpu_basic::pooled_uninit_output::PooledUninitOutput<f32>>::new::<&[usize]>` |
| 2.64% | 295 | `tenferro_tensor_core::col_major_strides` |
| 2.50% | 280 | `<fearless_simd::generated::avx512::Avx512 as fearless_simd::generated::simd_trait::Simd>::vectorize::vectorize_avx512::<...>` |

### `compute_t8` (forward_direct_vs_inference, 8T, job 505)

| share | samples | symbol |
|---:|---:|---|
| 9.45% | 1058 | `tenferro_cpu::analytic::typed_unary_view_tensor_with_pool::<...>` |
| 8.35% | 935 | `__memmove_avx512_unaligned_erms` |
| 7.18% | 804 | `strided_view::injectivity::interleaved_block` |
| 5.33% | 597 | `strided_basic::map_view::map_into_uninit_with_kernel::<...>` |
| 5.31% | 595 | `tenferro_cpu::analytic::exp_read_with_pool` |
| 4.35% | 487 | `tenferro_tensor::types::typed::construct::try_typed_tensor_from_vec_col_major::<...>` |
| 3.83% | 429 | `<tenferro_cpu::engine::CpuEngine as tenferro_tensor::backend::TensorAnalytic>::exp_read` |
| 3.72% | 416 | `<strided_view::view::StridedViewMut<core::mem::maybe_uninit::MaybeUninit<f32>>>::from_meta` |
| 3.08% | 345 | `<tenferro_cpu_basic::pooled_uninit_output::PooledUninitOutput<f32>>::new::<&[usize]>` |
| 2.81% | 315 | `<tinyvec::tinyvec::TinyVec<[usize; 8]> as core::iter::traits::collect::FromIterator<usize>>::from_iter::<...>` |
| 2.37% | 265 | `tenferro_tensor_core::col_major_strides` |
| 2.37% | 265 | `<fearless_simd::generated::avx512::Avx512 as fearless_simd::generated::simd_trait::Simd>::vectorize::vectorize_avx512::<...>` |

### `untracked_t1` (forward_eager_untracked, 1T, job 506)

| share | samples | symbol |
|---:|---:|---|
| 12.55% | 1903 | `__memmove_avx512_unaligned_erms` |
| 7.44% | 1129 | `tenferro_cpu::analytic::typed_unary_view_tensor_with_pool::<...>` |
| 7.20% | 1092 | `<tenferro_ad::eager::EagerTensor>::nary_op_in_session` |
| 5.18% | 786 | `strided_view::injectivity::interleaved_block` |
| 4.27% | 647 | `strided_basic::map_view::map_into_uninit_with_kernel::<...>` |
| 3.30% | 500 | `tenferro_tensor::types::typed::construct::try_typed_tensor_from_vec_col_major::<...>` |
| 3.25% | 493 | `tenferro_ad::eager_exec::exec_standard_op_on_tensor_reads_in_session` |
| 3.24% | 492 | `_int_free` |
| 2.83% | 430 | `<tenferro_cpu_basic::pooled_uninit_output::PooledUninitOutput<f32>>::new::<&[usize]>` |
| 2.25% | 342 | `tenferro_cpu::analytic::exp_read_with_pool` |
| 2.23% | 339 | `<tenferro_cpu_basic::buffer_pool::SharedPool as tenferro_tensor::storage::root::HostBufferRecycler<f32>>::recycle::<...>` |
| 2.12% | 322 | `<tenferro_cpu::engine::CpuEngine as tenferro_tensor::backend::TensorAnalytic>::exp_read` |

### `untracked_t8` (forward_eager_untracked, 8T, job 507)

| share | samples | symbol |
|---:|---:|---|
| 13.29% | 2046 | `__memmove_avx512_unaligned_erms` |
| 6.97% | 1073 | `<tenferro_ad::eager::EagerTensor>::nary_op_in_session` |
| 6.56% | 1010 | `tenferro_cpu::analytic::typed_unary_view_tensor_with_pool::<...>` |
| 5.28% | 813 | `strided_view::injectivity::interleaved_block` |
| 4.17% | 642 | `strided_basic::map_view::map_into_uninit_with_kernel::<...>` |
| 3.51% | 541 | `tenferro_tensor::types::typed::construct::try_typed_tensor_from_vec_col_major::<...>` |
| 3.14% | 484 | `<tenferro_cpu_basic::pooled_uninit_output::PooledUninitOutput<f32>>::new::<&[usize]>` |
| 3.13% | 482 | `_int_free` |
| 3.10% | 477 | `tenferro_ad::eager_exec::exec_standard_op_on_tensor_reads_in_session` |
| 2.53% | 390 | `<tenferro_cpu::engine::CpuEngine as tenferro_tensor::backend::TensorAnalytic>::exp_read` |
| 2.14% | 330 | `<tenferro_cpu_basic::buffer_pool::SharedPool as tenferro_tensor::storage::root::HostBufferRecycler<f32>>::recycle::<...>` |
| 2.08% | 321 | `<fearless_simd::generated::avx512::Avx512 as fearless_simd::generated::simd_trait::Simd>::vectorize::vectorize_avx512::<...>` |

### `tracked_t1` (forward_backward_eager_tracked, 1T, job 508)

| share | samples | symbol |
|---:|---:|---|
| 13.43% | 1574 | `__memmove_avx512_unaligned_erms` |
| 4.80% | 562 | `_int_malloc` |
| 3.81% | 447 | `tenferro_ad::eager::variants::backward_by_variants` |
| 2.01% | 236 | `tenferro_cpu::light_kernel::exec_binary_zip::<f32, tenferro_cpu::light_kernel::MulF32>` |
| 1.97% | 231 | `<tenferro_tensor::types::TypedTensor<f32>>::backend_family` |
| 1.97% | 231 | `<tenferro_tensor_core::layout::TensorLayout>::from_stored_compact_col_major` |
| 1.94% | 227 | `<tenferro_runtime::runtime::contract::signature::InputSignature>::matches_reads` |
| 1.85% | 217 | `tenferro_tensor_core::col_major_strides` |
| 1.80% | 211 | `<std::hash::random::RandomState as core::hash::BuildHasher>::hash_one::<&usize>` |
| 1.75% | 205 | `_int_free` |
| 1.60% | 187 | `tenferro_runtime::runtime::machinery::execution::execute_light_instruction` |
| 1.23% | 144 | `<alloc::vec::into_iter::IntoIter<core::option::Option<tenferro_tensor::types::TensorRead>> as core::iter::traits::iterator::Iterator>::try_fold::<...>` |

### `tracked_t8` (forward_backward_eager_tracked, 8T, job 509)

| share | samples | symbol |
|---:|---:|---|
| 13.30% | 1601 | `__memmove_avx512_unaligned_erms` |
| 4.68% | 563 | `_int_malloc` |
| 3.73% | 449 | `tenferro_ad::eager::variants::backward_by_variants` |
| 2.77% | 334 | `_int_free` |
| 2.14% | 258 | `<tenferro_runtime::runtime::contract::signature::InputSignature>::matches_reads` |
| 1.96% | 236 | `<tenferro_tensor_core::layout::TensorLayout>::from_stored_compact_col_major` |
| 1.84% | 221 | `tenferro_runtime::runtime::machinery::execution::execute_light_instruction` |
| 1.84% | 221 | `tenferro_tensor_core::col_major_strides` |
| 1.79% | 215 | `<tenferro_tensor::types::TypedTensor<f32>>::backend_family` |
| 1.78% | 214 | `<std::hash::random::RandomState as core::hash::BuildHasher>::hash_one::<&usize>` |
| 1.66% | 200 | `tenferro_cpu::light_kernel::exec_binary_zip::<f32, tenferro_cpu::light_kernel::MulF32>` |
| 1.48% | 178 | `tenferro_runtime::runtime::machinery::execution::collect_outputs` |

## Gap attribution (function + file:line)

Method: each arm's self-sample share is multiplied by its measured µs/op, so a function/line contribution to a gap is `share_A × µs_A − share_B × µs_B`. Positive contributors are listed in descending order until their cumulative delta reaches ≥80% of the gap; negative offsets are listed separately. Percentages in the A/B columns are the raw self-sample shares in each arm (as reported by perf, not the count-derived shares of the top-symbol tables). Raw reports use `--percent-limit 0.001` so the parsed share sums to ~100% (compute 100.4%, untracked 100.4%, tracked 102.3% because renamed duplicate symbols can appear in both symbol/srcline groups in perf's rounded output). Because of this duplicated/rounded overlap the tracked − untracked decompositions below are non-reconciling: their positive+negative net exceeds the measured gap by 0.075 µs at 1T (2.704 vs 2.629 µs) and 0.095 µs at 8T (2.901 vs 2.806 µs). Treat the attributed totals as a profile decomposition, not an exact additive reconstruction of the gap. The printed positive and negative totals also need not add to the printed net in the untracked − compute-only 8T and compute-only 8T − 1T sections.

### untracked − compute-only, 1T: `untracked_t1` 0.702 − `compute_t1` 0.491 = 0.211 µs

Parsed decomposition: positive 0.268 µs, negative -0.057 µs, net 0.211 µs.

**By named function** (positive contributors until ≥80% of the gap; dominant file:line shown):

| delta µs | share A | share B | cum / gap | function | dominant file:line |
|---:|---:|---:|---:|---|---|
| +0.0505 | 7.19% | 0.00% | 24.0% | `<tenferro_ad::eager::EagerTensor>::nary_op_in_session` | `tenferro-rs/crates/tenferro-ad/src/eager/ops.rs:340` |
| +0.0423 | 12.53% | 9.28% | 44.1% | `__memmove_avx512_unaligned_erms` | `../sysdeps/x86_64/multiarch/memmove-vec-unaligned-erms.S:497` |
| +0.0229 | 3.26% | 0.00% | 55.0% | `_int_free` | `./malloc/malloc.c:4658` |
| +0.0228 | 3.25% | 0.00% | 65.8% | `tenferro_ad::eager_exec::exec_standard_op_on_tensor_reads_in_session` | `tenferro-rs/crates/tenferro-ad/src/eager_exec.rs:372` |
| +0.0093 | 1.33% | 0.00% | 70.2% | `<tenferro_runtime::checkpoint::RetainedValue>::from_tensor` | `rustc/alloc/src/sync.rs:447` |
| +0.0081 | 1.16% | 0.00% | 74.1% | `<tenferro_ops::std_tensor_op::StdTensorOp as computegraph::traits::GraphOperation>::input_count` | `tenferro-rs/crates/tenferro-internal-ops/src/std_tensor_op.rs:553` |
| +0.0074 | 1.05% | 0.00% | 77.6% | `core::ptr::drop_glue::<tenferro_runtime::checkpoint::RetentionContainer>` | `rustc/core/src/ptr/mod.rs:848` |
| +0.0072 | 2.25% | 1.75% | 81.0% | `<tenferro_cpu_basic::buffer_pool::SharedPool as tenferro_tensor::storage::root::HostBufferRecycler<f32>>::recycle::<...>` | `rustc/alloc/src/vec/mod.rs:1006` |

Top negative offsets (functions):

| delta µs | share A | share B | function | dominant file:line |
|---:|---:|---:|---|---|
| -0.0129 | 2.26% | 5.85% | `tenferro_cpu::analytic::exp_read_with_pool` | `rustc/core/src/result.rs:1490` |
| -0.0106 | 0.00% | 2.15% | `perf_issue_case::latency_exp_chain::run::{closure#0}` | `src/bin/perf_issue_case/latency_exp_chain.rs:72` |
| -0.0087 | 2.12% | 4.80% | `<tenferro_cpu::engine::CpuEngine as tenferro_tensor::backend::TensorAnalytic>::exp_read` | `tenferro-rs/crates/tenferro-cpu/src/exec_session.rs:450` |
| -0.0051 | 1.12% | 2.64% | `tenferro_tensor_core::col_major_strides` | `tenferro-rs/crates/tenferro-tensor-core/src/lib.rs:368` |
| -0.0041 | 0.18% | 1.09% | `<alloc::collections::btree::map::entry::Entry<usize, alloc::vec::Vec<alloc::vec::Vec<f32>>>>::or_default` | `rustc/alloc/src/collections/btree/map/entry.rs:363` |
| -0.0030 | 1.56% | 2.84% | `<tinyvec::tinyvec::TinyVec<[usize; 8]> as core::iter::traits::collect::FromIterator<usize>>::from_iter::<...>` | `cargo/tinyvec-1.13.3/src/tinyvec.rs:1584` |

**By file:line** (positive contributors until ≥80% of the gap):

| delta µs | share A | share B | cum / gap | file:line | dominant function |
|---:|---:|---:|---:|---|---|
| +0.0161 | 4.47% | 3.10% | 7.7% | `rustc/core/src/ptr/mod.rs:848` | `core::ptr::drop_glue::<tenferro_runtime::checkpoint::RetentionContainer>` |
| +0.0127 | 1.81% | 0.00% | 13.7% | `tenferro-rs/crates/tenferro-ad/src/eager/ops.rs:340` | `<tenferro_ad::eager::EagerTensor>::nary_op_in_session` |
| +0.0095 | 1.36% | 0.00% | 18.2% | `./malloc/malloc.c:4658` | `_int_free` |
| +0.0073 | 1.04% | 0.00% | 21.7% | `../sysdeps/x86_64/multiarch/memmove-vec-unaligned-erms.S:497` | `__memmove_avx512_unaligned_erms` |
| +0.0073 | 2.26% | 1.75% | 25.2% | `rustc/core/src/result.rs:0` | `<tenferro_ad::eager::EagerTensor>::nary_op_in_session` |
| +0.0070 | 1.00% | 0.00% | 28.5% | `../sysdeps/x86_64/multiarch/memmove-vec-unaligned-erms.S:498` | `__memmove_avx512_unaligned_erms` |
| +0.0055 | 0.79% | 0.00% | 31.1% | `tenferro-rs/crates/tenferro-ad/src/eager_exec.rs:372` | `tenferro_ad::eager_exec::exec_standard_op_on_tensor_reads_in_session` |
| +0.0053 | 0.75% | 0.00% | 33.6% | `tenferro-rs/crates/tenferro-ad/src/eager_exec.rs:679` | `tenferro_ad::eager_exec::exec_standard_op_on_tensor_reads_in_session` |
| +0.0052 | 1.14% | 0.57% | 36.1% | `cargo/strided-view-0.18.0/src/view.rs:464` | `strided_view::view::from_meta::<f32, strided_traits::element_op::Identity>` |
| +0.0052 | 0.74% | 0.00% | 38.6% | `tenferro-rs/crates/tenferro-internal-ops/src/std_tensor_op.rs:553` | `<tenferro_ops::std_tensor_op::StdTensorOp as computegraph::traits::GraphOperation>::input_count` |
| +0.0044 | 0.75% | 0.17% | 40.7% | `tenferro-rs/crates/tenferro-cpu/src/exec_session.rs:291` | `<tenferro_cpu::engine::CpuEngine as tenferro_tensor::backend::TensorAnalytic>::exp_read` |
| +0.0044 | 0.63% | 0.00% | 42.8% | `./malloc/malloc.c:3165` | `_int_free` |
| +0.0043 | 0.61% | 0.00% | 44.8% | `tenferro-rs/crates/tenferro-ad/src/eager/ops.rs:0` | `<tenferro_ad::eager::EagerTensor>::nary_op_in_session` |
| +0.0042 | 0.60% | 0.00% | 46.8% | `tenferro-rs/crates/tenferro-ad/src/eager/ops.rs:373` | `<tenferro_ad::eager::EagerTensor>::nary_op_in_session` |
| +0.0040 | 0.57% | 0.00% | 48.7% | `../sysdeps/x86_64/multiarch/memmove-vec-unaligned-erms.S:496` | `__memmove_avx512_unaligned_erms` |
| +0.0039 | 2.37% | 2.60% | 50.5% | `rustc/core/src/result.rs:2177` | `tenferro_ad::eager_exec::exec_standard_op_on_tensor_reads_in_session` |
| +0.0036 | 0.51% | 0.00% | 52.2% | `./malloc/malloc.c:4495` | `_int_free` |
| +0.0031 | 0.44% | 0.00% | 53.7% | `../sysdeps/x86_64/multiarch/memmove-vec-unaligned-erms.S:489` | `__memmove_avx512_unaligned_erms` |
| +0.0030 | 0.45% | 0.04% | 55.1% | `rustc/alloc/src/vec/mod.rs:1006` | `<tenferro_cpu_basic::buffer_pool::SharedPool as tenferro_tensor::storage::root::HostBufferRecycler<f32>>::recycle::<...>` |
| +0.0028 | 0.40% | 0.00% | 56.4% | `tenferro-rs/crates/tenferro-ad/src/eager.rs:5473` | `<tenferro_ad::eager::EagerTensor>::nary_op_in_session` |
| +0.0027 | 0.39% | 0.00% | 57.7% | `tenferro-rs/crates/tenferro-ad/src/eager/ops.rs:388` | `<tenferro_ad::eager::EagerTensor>::nary_op_in_session` |
| +0.0027 | 0.38% | 0.00% | 59.0% | `rustc/alloc/src/sync.rs:447` | `<tenferro_runtime::checkpoint::RetainedValue>::from_tensor` |
| +0.0025 | 0.35% | 0.00% | 60.2% | `src/bin/perf_issue_case/latency_exp_chain.rs:111` | `perf_issue_case::latency_exp_chain::run::{closure#1}::{closure#0}` |
| +0.0024 | 0.41% | 0.09% | 61.3% | `tenferro-rs/crates/tenferro-cpu-basic/src/buffer_pool.rs:407` | `<tenferro_cpu_basic::buffer_pool::SharedPool as tenferro_tensor::storage::root::HostBufferRecycler<f32>>::recycle::<...>` |
| +0.0024 | 0.74% | 0.57% | 62.5% | `rustc/core/src/result.rs:2176` | `tenferro_ad::eager_exec::exec_standard_op_on_tensor_reads_in_session` |
| +0.0024 | 0.34% | 0.00% | 63.6% | `tenferro-rs/crates/tenferro-ad/src/eager_exec.rs:333` | `tenferro_ad::eager_exec::exec_standard_op_on_tensor_reads_with_session` |
| +0.0024 | 0.34% | 0.00% | 64.7% | `./malloc/malloc.c:3163` | `_int_free` |
| +0.0024 | 0.41% | 0.10% | 65.9% | `tenferro-rs/crates/tenferro-cpu-basic/src/buffer_pool.rs:320` | `<f32 as tenferro_cpu_basic::buffer_pool::private::Sealed>::pool_acquire_uninit_tracked` |
| +0.0022 | 0.32% | 0.00% | 66.9% | `tenferro-rs/crates/tenferro-ad/src/eager/ops.rs:421` | `<tenferro_ad::eager::EagerTensor>::nary_op_in_session` |
| +0.0022 | 0.32% | 0.00% | 68.0% | `../sysdeps/x86_64/multiarch/memmove-vec-unaligned-erms.S:553` | `__memmove_avx512_unaligned_erms` |
| +0.0022 | 0.46% | 0.20% | 69.1% | `tenferro-rs/crates/tenferro-cpu-basic/src/pooled_uninit_output.rs:210` | `<tenferro_cpu_basic::pooled_uninit_output::PooledUninitOutput<f32>>::as_uninit_view_mut` |
| +0.0022 | 0.35% | 0.05% | 70.1% | `rustc/core/src/ptr/mod.rs:1966` | `<tenferro_cpu_basic::buffer_pool::SharedPool as tenferro_tensor::storage::root::HostBufferRecycler<f32>>::recycle::<...>` |
| +0.0021 | 0.46% | 0.22% | 71.1% | `../sysdeps/x86_64/multiarch/memmove-vec-unaligned-erms.S:407` | `__memmove_avx512_unaligned_erms` |
| +0.0021 | 0.30% | 0.00% | 72.1% | `tenferro-rs/crates/tenferro-ad/src/eager_exec.rs:91` | `tenferro_ad::eager_exec::exec_standard_op_on_tensor_reads_in_session` |
| +0.0020 | 0.53% | 0.35% | 73.1% | `tenferro-rs/crates/tenferro-cpu-basic/src/pooled_uninit_output.rs:97` | `<tenferro_cpu_basic::pooled_uninit_output::PooledUninitOutput<f32>>::new::<&[usize]>` |
| +0.0019 | 0.50% | 0.32% | 74.0% | `tenferro-rs/crates/tenferro-cpu-basic/src/pooled_uninit_output.rs:106` | `<tenferro_cpu_basic::pooled_uninit_output::PooledUninitOutput<f32>>::new::<&[usize]>` |
| +0.0019 | 0.27% | 0.00% | 74.9% | `tenferro-rs/crates/tenferro-ad/src/eager/ops.rs:427` | `<tenferro_ad::eager::EagerTensor>::nary_op_in_session` |
| +0.0019 | 0.54% | 0.39% | 75.8% | `cargo/tinyvec-1.13.3/src/tinyvec.rs:28` | `tenferro_tensor::types::typed::construct::try_typed_tensor_from_vec_col_major::<...>` |
| +0.0018 | 0.25% | 0.00% | 76.6% | `tenferro-rs/crates/tenferro-runtime/src/checkpoint.rs:173` | `<tenferro_runtime::checkpoint::RetainedValue>::from_tensor` |
| +0.0017 | 0.76% | 0.73% | 77.5% | `tenferro-rs/crates/tenferro-cpu/src/analytic.rs:354` | `tenferro_cpu::analytic::typed_unary_view_tensor_with_pool::<...>` |
| +0.0017 | 0.44% | 0.29% | 78.3% | `rustc/core/src/sync/atomic.rs:4474` | `<tenferro_tensor::types::HostData<f32> as core::ops::drop::Drop>::drop` |
| +0.0017 | 0.93% | 0.99% | 79.0% | `rustc/core/src/iter/adapters/zip.rs:300` | `strided_view::injectivity::validate_injective_layout_inputs` |
| +0.0016 | 0.23% | 0.00% | 79.8% | `tenferro-rs/crates/tenferro-ad/src/eager_exec.rs:0` | `tenferro_ad::eager_exec::exec_standard_op_on_tensor_reads_in_session` |
| +0.0016 | 0.23% | 0.00% | 80.6% | `../sysdeps/x86_64/multiarch/memmove-vec-unaligned-erms.S:554` | `__memmove_avx512_unaligned_erms` |

Top negative file:line offsets:

| delta µs | share A | share B | file:line | dominant function |
|---:|---:|---:|---|---|
| -0.0063 | 1.18% | 2.97% | `rustc/core/src/result.rs:1490` | `tenferro_cpu::analytic::exp_read_with_pool` |
| -0.0057 | 0.21% | 1.47% | `tenferro-rs/crates/tenferro-cpu/src/exec_session.rs:450` | `<tenferro_cpu::engine::CpuEngine as tenferro_tensor::backend::TensorAnalytic>::exp_read` |
| -0.0046 | 0.00% | 0.93% | `src/bin/perf_issue_case/latency_exp_chain.rs:72` | `perf_issue_case::latency_exp_chain::run::{closure#0}` |
| -0.0043 | 0.20% | 1.16% | `rustc/core/src/ptr/mod.rs:1758` | `<tenferro_cpu::engine::CpuEngine as tenferro_tensor::backend::TensorAnalytic>::exp_read` |
| -0.0039 | 0.07% | 0.90% | `rustc/alloc/src/collections/btree/map/entry.rs:363` | `<alloc::collections::btree::map::entry::Entry<usize, alloc::vec::Vec<alloc::vec::Vec<f32>>>>::or_default` |

### untracked − compute-only, 8T: `untracked_t8` 0.641 − `compute_t8` 0.509 = 0.132 µs

Parsed decomposition: positive 0.211 µs, negative -0.078 µs, net 0.132 µs.

**By named function** (positive contributors until ≥80% of the gap; dominant file:line shown):

| delta µs | share A | share B | cum / gap | function | dominant file:line |
|---:|---:|---:|---:|---|---|
| +0.0453 | 7.07% | 0.00% | 34.4% | `<tenferro_ad::eager::EagerTensor>::nary_op_in_session` | `tenferro-rs/crates/tenferro-ad/src/eager/ops.rs:340` |
| +0.0429 | 13.39% | 8.44% | 66.9% | `__memmove_avx512_unaligned_erms` | `../sysdeps/x86_64/multiarch/memmove-vec-unaligned-erms.S:497` |
| +0.0201 | 3.15% | 0.01% | 82.2% | `_int_free` | `./malloc/malloc.c:4658` |

Top negative offsets (functions):

| delta µs | share A | share B | function | dominant file:line |
|---:|---:|---:|---|---|
| -0.0146 | 1.97% | 5.35% | `tenferro_cpu::analytic::exp_read_with_pool` | `rustc/core/src/result.rs:1490` |
| -0.0091 | 0.00% | 1.78% | `perf_issue_case::latency_exp_chain::run::{closure#0}` | `src/bin/perf_issue_case/latency_exp_chain.rs:72` |
| -0.0075 | 1.09% | 2.84% | `<tinyvec::tinyvec::TinyVec<[usize; 8]> as core::iter::traits::collect::FromIterator<usize>>::from_iter::<...>` | `cargo/tinyvec-1.13.3/src/tinyvec.rs:1584` |
| -0.0060 | 6.62% | 9.51% | `tenferro_cpu::analytic::typed_unary_view_tensor_with_pool::<...>` | `tenferro-rs/crates/tenferro-cpu/src/analytic.rs:354` |
| -0.0059 | 2.06% | 3.75% | `<strided_view::view::StridedViewMut<core::mem::maybe_uninit::MaybeUninit<f32>>>::from_meta` | `cargo/tinyvec-1.13.3/src/arrayvec.rs:0` |
| -0.0045 | 0.98% | 2.12% | `tenferro_cpu_basic::pooled_uninit_output::checked_compact_strides` | `tenferro-rs/crates/tenferro-cpu-basic/src/pooled_uninit_output.rs:32` |

**By file:line** (positive contributors until ≥80% of the gap):

| delta µs | share A | share B | cum / gap | file:line | dominant function |
|---:|---:|---:|---:|---|---|
| +0.0112 | 1.74% | 0.00% | 8.5% | `tenferro-rs/crates/tenferro-ad/src/eager/ops.rs:340` | `<tenferro_ad::eager::EagerTensor>::nary_op_in_session` |
| +0.0072 | 1.13% | 0.00% | 14.0% | `./malloc/malloc.c:4658` | `_int_free` |
| +0.0065 | 1.13% | 0.15% | 18.9% | `tenferro-rs/crates/tenferro-cpu/src/exec_session.rs:291` | `<tenferro_cpu::engine::CpuEngine as tenferro_tensor::backend::TensorAnalytic>::exp_read` |
| +0.0061 | 0.95% | 0.00% | 23.5% | `../sysdeps/x86_64/multiarch/memmove-vec-unaligned-erms.S:498` | `__memmove_avx512_unaligned_erms` |
| +0.0061 | 0.95% | 0.00% | 28.1% | `../sysdeps/x86_64/multiarch/memmove-vec-unaligned-erms.S:497` | `__memmove_avx512_unaligned_erms` |
| +0.0058 | 0.90% | 0.00% | 32.5% | `tenferro-rs/crates/tenferro-ad/src/eager_exec.rs:372` | `tenferro_ad::eager_exec::exec_standard_op_on_tensor_reads_in_session` |
| +0.0052 | 2.26% | 1.82% | 36.5% | `rustc/core/src/result.rs:0` | `<tenferro_ad::eager::EagerTensor>::nary_op_in_session` |
| +0.0046 | 0.71% | 0.00% | 39.9% | `tenferro-rs/crates/tenferro-internal-ops/src/std_tensor_op.rs:553` | `<tenferro_ops::std_tensor_op::StdTensorOp as computegraph::traits::GraphOperation>::input_count` |
| +0.0041 | 0.64% | 0.00% | 43.0% | `tenferro-rs/crates/tenferro-ad/src/eager_exec.rs:679` | `tenferro_ad::eager_exec::exec_standard_op_on_tensor_reads_in_session` |
| +0.0040 | 3.22% | 3.27% | 46.1% | `rustc/core/src/ptr/mod.rs:848` | `core::ptr::drop_glue::<tenferro_ad::eager::EagerValue>` |
| +0.0040 | 0.62% | 0.00% | 49.1% | `./malloc/malloc.c:3165` | `_int_free` |
| +0.0037 | 0.58% | 0.00% | 51.9% | `./malloc/malloc.c:4495` | `_int_free` |
| +0.0037 | 0.57% | 0.00% | 54.7% | `../sysdeps/x86_64/multiarch/memmove-vec-unaligned-erms.S:496` | `__memmove_avx512_unaligned_erms` |
| +0.0035 | 0.55% | 0.00% | 57.3% | `tenferro-rs/crates/tenferro-ad/src/eager/ops.rs:373` | `<tenferro_ad::eager::EagerTensor>::nary_op_in_session` |
| +0.0035 | 2.48% | 2.43% | 60.0% | `rustc/core/src/result.rs:2177` | `<tenferro_ad::eager::EagerTensor>::nary_op_in_session` |
| +0.0034 | 0.53% | 0.00% | 62.6% | `tenferro-rs/crates/tenferro-ad/src/eager/ops.rs:388` | `<tenferro_ad::eager::EagerTensor>::nary_op_in_session` |
| +0.0031 | 0.48% | 0.00% | 64.9% | `../sysdeps/x86_64/multiarch/memmove-vec-unaligned-erms.S:489` | `__memmove_avx512_unaligned_erms` |
| +0.0029 | 0.49% | 0.05% | 67.1% | `rustc/core/src/ptr/mod.rs:1966` | `<tenferro_cpu_basic::buffer_pool::SharedPool as tenferro_tensor::storage::root::HostBufferRecycler<f32>>::recycle::<...>` |
| +0.0029 | 0.45% | 0.00% | 69.3% | `tenferro-rs/crates/tenferro-ad/src/eager/ops.rs:0` | `<tenferro_ad::eager::EagerTensor>::nary_op_in_session` |
| +0.0029 | 0.74% | 0.37% | 71.5% | `rustc/core/src/sync/atomic.rs:4474` | `<tenferro_tensor::types::HostData<f32> as core::ops::drop::Drop>::drop` |
| +0.0026 | 0.40% | 0.00% | 73.4% | `tenferro-rs/crates/tenferro-ad/src/eager/ops.rs:427` | `<tenferro_ad::eager::EagerTensor>::nary_op_in_session` |
| +0.0024 | 0.37% | 0.00% | 75.2% | `./malloc/malloc.c:3163` | `_int_free` |
| +0.0024 | 0.60% | 0.29% | 77.0% | `tenferro-rs/crates/tenferro-cpu-basic/src/pooled_uninit_output.rs:97` | `<tenferro_cpu_basic::pooled_uninit_output::PooledUninitOutput<f32>>::new::<&[usize]>` |
| +0.0023 | 0.36% | 0.00% | 78.8% | `rustc/alloc/src/sync.rs:447` | `<tenferro_runtime::checkpoint::RetainedValue>::from_tensor` |
| +0.0023 | 0.51% | 0.19% | 80.5% | `tenferro-rs/crates/tenferro-cpu-basic/src/pooled_uninit_output.rs:210` | `<tenferro_cpu_basic::pooled_uninit_output::PooledUninitOutput<f32>>::as_uninit_view_mut` |

Top negative file:line offsets:

| delta µs | share A | share B | file:line | dominant function |
|---:|---:|---:|---|---|
| -0.0066 | 0.64% | 2.10% | `rustc/core/src/result.rs:1490` | `tenferro_cpu::analytic::exp_read_with_pool` |
| -0.0058 | 0.00% | 1.13% | `src/bin/perf_issue_case/latency_exp_chain.rs:72` | `perf_issue_case::latency_exp_chain::run::{closure#0}` |
| -0.0042 | 0.29% | 1.18% | `rustc/core/src/ptr/mod.rs:1758` | `<tenferro_cpu::engine::CpuEngine as tenferro_tensor::backend::TensorAnalytic>::exp_read` |
| -0.0039 | 0.67% | 1.61% | `cargo/tinyvec-1.13.3/src/tinyvec.rs:1584` | `<tinyvec::tinyvec::TinyVec<[usize; 8]> as core::iter::traits::collect::FromIterator<usize>>::from_iter::<...>` |
| -0.0037 | 0.20% | 0.98% | `tenferro-rs/crates/tenferro-tensor-core/src/lib.rs:368` | `tenferro_tensor_core::col_major_strides` |

### 8T − 1T, compute-only: `compute_t8` 0.509 − `compute_t1` 0.491 = 0.018 µs

Parsed decomposition: positive 0.038 µs, negative -0.020 µs, net 0.019 µs.

**By named function** (positive contributors until ≥80% of the gap; dominant file:line shown):

| delta µs | share A | share B | cum / gap | function | dominant file:line |
|---:|---:|---:|---:|---|---|
| +0.0053 | 7.27% | 6.47% | 28.9% | `strided_view::injectivity::interleaved_block` | `rustc/core/src/num/uint_macros.rs:3242` |
| +0.0042 | 2.12% | 1.35% | 51.9% | `tenferro_cpu_basic::pooled_uninit_output::checked_compact_strides` | `tenferro-rs/crates/tenferro-cpu-basic/src/pooled_uninit_output.rs:32` |
| +0.0037 | 3.75% | 3.13% | 72.4% | `<strided_view::view::StridedViewMut<core::mem::maybe_uninit::MaybeUninit<f32>>>::from_meta` | `cargo/tinyvec-1.13.3/src/arrayvec.rs:0` |
| +0.0028 | 3.17% | 2.72% | 87.8% | `<tenferro_cpu_basic::pooled_uninit_output::PooledUninitOutput<f32>>::new::<&[usize]>` | `rustc/core/src/result.rs:0` |

Top negative offsets (functions):

| delta µs | share A | share B | function | dominant file:line |
|---:|---:|---:|---|---|
| -0.0039 | 3.86% | 4.80% | `<tenferro_cpu::engine::CpuEngine as tenferro_tensor::backend::TensorAnalytic>::exp_read` | `tenferro-rs/crates/tenferro-cpu/src/exec_session.rs:450` |
| -0.0026 | 8.44% | 9.28% | `__memmove_avx512_unaligned_erms` | `../sysdeps/x86_64/multiarch/memmove-vec-unaligned-erms.S:380` |
| -0.0017 | 0.65% | 1.01% | `core::ptr::drop_glue::<tenferro_tensor::types::Tensor>` | `rustc/core/src/ptr/mod.rs:848` |
| -0.0015 | 1.78% | 2.15% | `perf_issue_case::latency_exp_chain::run::{closure#0}` | `tenferro-rs/crates/tenferro-tensor/src/types/erased/read_write.rs:187` |
| -0.0015 | 5.35% | 5.85% | `tenferro_cpu::analytic::exp_read_with_pool` | `rustc/core/src/result.rs:1490` |
| -0.0012 | 1.12% | 1.41% | `tenferro_cpu_basic::buffer_pool::take_best_fit::<f32>` | `rustc/alloc/src/collections/btree/navigate.rs:335` |

**By file:line** (positive contributors until ≥80% of the gap):

| delta µs | share A | share B | cum / gap | file:line | dominant function |
|---:|---:|---:|---:|---|---|
| +0.0029 | 1.27% | 0.73% | 15.9% | `tenferro-rs/crates/tenferro-cpu/src/analytic.rs:354` | `tenferro_cpu::analytic::typed_unary_view_tensor_with_pool::<...>` |
| +0.0022 | 0.63% | 0.21% | 27.9% | `tenferro-rs/crates/tenferro-tensor-core/src/layout.rs:251` | `<tenferro_tensor_core::layout::TensorLayout>::from_stored_compact_col_major` |
| +0.0020 | 0.64% | 0.26% | 38.8% | `tenferro-rs/crates/tenferro-cpu/src/analytic.rs:377` | `tenferro_cpu::analytic::typed_unary_view_tensor_with_pool::<...>` |
| +0.0018 | 0.90% | 0.56% | 48.9% | `tenferro-rs/crates/tenferro-cpu/src/exec_session.rs:290` | `<tenferro_cpu::engine::CpuEngine as tenferro_tensor::backend::TensorAnalytic>::exp_read` |
| +0.0016 | 0.94% | 0.64% | 58.0% | `cargo/tinyvec-1.13.3/src/arrayvec.rs:0` | `<strided_view::view::StridedViewMut<core::mem::maybe_uninit::MaybeUninit<f32>>>::from_meta` |
| +0.0016 | 2.05% | 1.81% | 66.5% | `rustc/core/src/num/uint_macros.rs:3242` | `strided_view::injectivity::interleaved_block` |
| +0.0014 | 3.27% | 3.10% | 74.4% | `rustc/core/src/ptr/mod.rs:848` | `core::ptr::drop_glue::<tenferro_cpu_basic::pooled_uninit_output::PooledUninitOutput<f32>>` |
| +0.0014 | 0.40% | 0.13% | 82.1% | `tenferro-rs/crates/tenferro-cpu-basic/src/pooled_uninit_output.rs:32` | `tenferro_cpu_basic::pooled_uninit_output::checked_compact_strides` |

Top negative file:line offsets:

| delta µs | share A | share B | file:line | dominant function |
|---:|---:|---:|---|---|
| -0.0052 | 0.40% | 1.47% | `tenferro-rs/crates/tenferro-cpu/src/exec_session.rs:450` | `<tenferro_cpu::engine::CpuEngine as tenferro_tensor::backend::TensorAnalytic>::exp_read` |
| -0.0039 | 2.10% | 2.97% | `rustc/core/src/result.rs:1490` | `tenferro_cpu::analytic::exp_read_with_pool` |
| -0.0027 | 0.71% | 1.29% | `../sysdeps/x86_64/multiarch/memmove-vec-unaligned-erms.S:380` | `__memmove_avx512_unaligned_erms` |
| -0.0023 | 1.40% | 1.93% | `tenferro-rs/crates/tenferro-cpu/src/analytic.rs:358` | `tenferro_cpu::analytic::typed_unary_view_tensor_with_pool::<...>` |
| -0.0023 | 0.07% | 0.55% | `tenferro-rs/crates/tenferro-tensor/src/types/erased/read_write.rs:187` | `perf_issue_case::latency_exp_chain::run::{closure#0}` |

### tracked − untracked, 1T: `tracked_t1` 3.331 − `untracked_t1` 0.702 = 2.629 µs

Parsed decomposition: positive 2.798 µs, negative -0.094 µs, net 2.704 µs (non-reconciling: the tracked attribution total exceeds the 2.629 µs measured gap by 0.075 µs because of duplicate symbol/srcline entries; see the method note above).

**By named function** (positive contributors until ≥80% of the gap; dominant file:line shown):

| delta µs | share A | share B | cum / gap | function | dominant file:line |
|---:|---:|---:|---:|---|---|
| +0.3597 | 13.44% | 12.53% | 13.7% | `__memmove_avx512_unaligned_erms` | `../sysdeps/x86_64/multiarch/memmove-vec-unaligned-erms.S:490` |
| +0.1612 | 4.85% | 0.05% | 19.8% | `_int_malloc` | `./malloc/malloc.c:4169` |
| +0.1279 | 3.84% | 0.00% | 24.7% | `tenferro_ad::eager::variants::backward_by_variants` | `rustc/core/src/result.rs:2177` |
| +0.0737 | 2.33% | 0.56% | 27.5% | `<tenferro_tensor_core::layout::TensorLayout>::from_stored_compact_col_major` | `tenferro-rs/crates/tenferro-tensor-core/src/layout.rs:244` |
| +0.0709 | 2.13% | 0.00% | 30.2% | `<std::hash::random::RandomState as core::hash::BuildHasher>::hash_one::<&usize>` | `rustc/core/src/intrinsics/mod.rs:2142` |
| +0.0689 | 2.07% | 0.00% | 32.8% | `tenferro_cpu::light_kernel::exec_binary_zip::<f32, tenferro_cpu::light_kernel::MulF32>` | `tenferro-rs/crates/tenferro-cpu/src/light_kernel.rs:1561` |
| +0.0659 | 1.98% | 0.00% | 35.3% | `<tenferro_tensor::types::TypedTensor<f32>>::backend_family` | `rustc/core/src/result.rs:1618` |
| +0.0649 | 1.95% | 0.00% | 37.8% | `<tenferro_runtime::runtime::contract::signature::InputSignature>::matches_reads` | `tenferro-rs/crates/tenferro-runtime/src/runtime/contract/signature.rs:145` |
| +0.0544 | 1.87% | 1.12% | 39.9% | `tenferro_tensor_core::col_major_strides` | `tenferro-rs/crates/tenferro-tensor-core/src/lib.rs:357` |
| +0.0540 | 1.62% | 0.00% | 41.9% | `tenferro_runtime::runtime::machinery::execution::execute_light_instruction` | `rustc/core/src/result.rs:2177` |
| +0.0413 | 1.24% | 0.00% | 43.5% | `<alloc::vec::into_iter::IntoIter<core::option::Option<tenferro_tensor::types::TensorRead>> as core::iter::traits::iterator::Iterator>::try_fold::<...>` | `rustc/core/src/ptr/mod.rs:1966` |
| +0.0403 | 1.21% | 0.00% | 45.0% | `<core::hash::sip::Hasher<core::hash::sip::Sip13Rounds> as core::hash::Hasher>::write` | `rustc/core/src/hash/sip.rs:0` |
| +0.0402 | 1.22% | 0.06% | 46.5% | `_int_free_merge_chunk` | `./malloc/malloc.c:4702` |
| +0.0380 | 1.19% | 0.24% | 48.0% | `malloc` | `./malloc/malloc.c:3294` |
| +0.0364 | 1.78% | 3.26% | 49.4% | `_int_free` | `./malloc/malloc.c:4495` |
| +0.0363 | 1.09% | 0.00% | 50.7% | `unlink_chunk.isra.0` | `./malloc/malloc.c:1620` |
| +0.0353 | 1.06% | 0.00% | 52.1% | `tenferro_runtime::runtime::machinery::execution::collect_outputs` | `rustc/core/src/ptr/mod.rs:848` |
| +0.0323 | 0.97% | 0.00% | 53.3% | `<std::hash::random::RandomState as core::hash::BuildHasher>::hash_one::<&(usize, u8)>` | `rustc/core/src/intrinsics/mod.rs:2142` |
| +0.0300 | 0.90% | 0.00% | 54.5% | `<alloc::sync::Arc<tenferro_ad::eager::semantic::SemanticNode>>::drop_slow` | `rustc/core/src/ptr/mod.rs:848` |
| +0.0296 | 0.89% | 0.00% | 55.6% | `tenferro_ad::eager::residuals::finish_residuals` | `rustc/std/src/sync/once_lock.rs:308` |

Top negative offsets (functions):

| delta µs | share A | share B | function | dominant file:line |
|---:|---:|---:|---|---|
| -0.0231 | 0.88% | 7.47% | `tenferro_cpu::analytic::typed_unary_view_tensor_with_pool::<...>` | `tenferro-rs/crates/tenferro-cpu/src/analytic.rs:358` |
| -0.0125 | 1.14% | 7.19% | `<tenferro_ad::eager::EagerTensor>::nary_op_in_session` | `tenferro-rs/crates/tenferro-ad/src/eager/ops.rs:340` |
| -0.0105 | 0.37% | 3.25% | `tenferro_ad::eager_exec::exec_standard_op_on_tensor_reads_in_session` | `tenferro-rs/crates/tenferro-ad/src/eager_exec.rs:372` |
| -0.0071 | 0.03% | 1.16% | `<tenferro_ops::std_tensor_op::StdTensorOp as computegraph::traits::GraphOperation>::input_count` | `tenferro-rs/crates/tenferro-internal-ops/src/std_tensor_op.rs:553` |
| -0.0068 | 0.89% | 5.19% | `strided_view::injectivity::interleaved_block` | `rustc/core/src/iter/adapters/zip.rs:0` |
| -0.0052 | 0.32% | 2.26% | `tenferro_cpu::analytic::exp_read_with_pool` | `rustc/core/src/result.rs:1490` |

**By file:line** (positive contributors until ≥80% of the gap):

| delta µs | share A | share B | cum / gap | file:line | dominant function |
|---:|---:|---:|---:|---|---|
| +0.1185 | 4.50% | 4.47% | 4.5% | `rustc/core/src/ptr/mod.rs:848` | `core::ptr::drop_glue::<tenferro_ops::std_tensor_op::StdTensorOp>` |
| +0.0507 | 1.54% | 0.09% | 6.4% | `tenferro-rs/crates/tenferro-tensor-core/src/lib.rs:357` | `tenferro_tensor_core::col_major_strides` |
| +0.0403 | 1.21% | 0.00% | 8.0% | `rustc/core/src/intrinsics/mod.rs:2142` | `<std::hash::random::RandomState as core::hash::BuildHasher>::hash_one::<&usize>` |
| +0.0392 | 1.25% | 0.35% | 9.5% | `rustc/core/src/ptr/mod.rs:1966` | `<alloc::vec::into_iter::IntoIter<core::option::Option<tenferro_tensor::types::TensorRead>> as core::iter::traits::iterator::Iterator>::try_fold::<...>` |
| +0.0387 | 1.66% | 2.37% | 10.9% | `rustc/core/src/result.rs:2177` | `tenferro_runtime::runtime::machinery::execution::execute_light_instruction` |
| +0.0365 | 1.16% | 0.31% | 12.3% | `??:0` | `[kernel A]` |
| +0.0238 | 0.72% | 0.02% | 13.2% | `rustc/alloc/src/alloc.rs:205` | `<alloc::sync::Arc<tenferro_ad::eager::semantic::SemanticNode>>::drop_slow` |
| +0.0234 | 0.73% | 0.13% | 14.1% | `../sysdeps/x86_64/multiarch/memmove-vec-unaligned-erms.S:490` | `__memmove_avx512_unaligned_erms` |
| +0.0220 | 0.66% | 0.00% | 14.9% | `rustc/core/src/num/uint_macros.rs:2682` | `<std::hash::random::RandomState as core::hash::BuildHasher>::hash_one::<&usize>` |
| +0.0205 | 0.67% | 0.26% | 15.7% | `tenferro-rs/crates/tenferro-tensor/src/memory.rs:146` | `<tenferro_tensor::memory::Placement as core::clone::Clone>::clone` |
| +0.0204 | 1.09% | 2.26% | 16.5% | `rustc/core/src/result.rs:0` | `<tenferro_tensor::types::TypedTensor<num_complex::Complex<f64>>>::physical_layout` |
| +0.0201 | 0.63% | 0.12% | 17.3% | `../sysdeps/x86_64/multiarch/memmove-vec-unaligned-erms.S:491` | `__memmove_avx512_unaligned_erms` |
| +0.0197 | 0.61% | 0.09% | 18.0% | `rustc/alloc/src/raw_vec/mod.rs:0` | `<alloc::raw_vec::RawVecInner>::try_allocate_in` |
| +0.0194 | 0.75% | 0.79% | 18.8% | `rustc/core/src/slice/iter/macros.rs:0` | `tenferro_ad::eager::residuals::finish_residuals` |
| +0.0182 | 0.64% | 0.44% | 19.5% | `../sysdeps/x86_64/multiarch/memmove-vec-unaligned-erms.S:489` | `__memmove_avx512_unaligned_erms` |
| +0.0182 | 0.58% | 0.16% | 20.1% | `tenferro-rs/crates/tenferro-tensor-core/src/layout.rs:251` | `<tenferro_tensor_core::layout::TensorLayout>::from_stored_compact_col_major` |
| +0.0167 | 0.69% | 0.89% | 20.8% | `rustc/core/src/ptr/non_null.rs:1663` | `tenferro_ad::eager::variants::backward_by_variants` |
| +0.0158 | 0.51% | 0.17% | 21.4% | `../sysdeps/x86_64/multiarch/memmove-vec-unaligned-erms.S:405` | `__memmove_avx512_unaligned_erms` |
| +0.0155 | 0.66% | 0.92% | 22.0% | `cargo/tinyvec-1.13.3/src/tinyvec.rs:1584` | `<tinyvec::tinyvec::TinyVec<[isize; 8]> as core::iter::traits::collect::FromIterator<isize>>::from_iter::<...>` |
| +0.0150 | 0.48% | 0.14% | 22.5% | `tenferro-rs/crates/tenferro-runtime/src/checkpoint.rs:385` | `<tenferro_runtime::checkpoint::RetainedValue>::tensor_read` |

Line-level contributors are diffuse: 20 positive file:line rows total 0.593 µs (22.5% of the gap); the complete list is in the raw `perf_symbol_srcline.txt` report.

Top negative file:line offsets:

| delta µs | share A | share B | file:line | dominant function |
|---:|---:|---:|---|---|
| -0.0117 | 0.03% | 1.81% | `tenferro-rs/crates/tenferro-ad/src/eager/ops.rs:340` | `<tenferro_ad::eager::EagerTensor>::nary_op_in_session` |
| -0.0073 | 0.08% | 1.42% | `tenferro-rs/crates/tenferro-cpu/src/analytic.rs:358` | `tenferro_cpu::analytic::typed_unary_view_tensor_with_pool::<...>` |
| -0.0055 | 0.00% | 0.79% | `tenferro-rs/crates/tenferro-ad/src/eager_exec.rs:372` | `tenferro_ad::eager_exec::exec_standard_op_on_tensor_reads_in_session` |
| -0.0052 | 0.00% | 0.74% | `tenferro-rs/crates/tenferro-internal-ops/src/std_tensor_op.rs:553` | `<tenferro_ops::std_tensor_op::StdTensorOp as computegraph::traits::GraphOperation>::input_count` |
| -0.0042 | 0.00% | 0.60% | `tenferro-rs/crates/tenferro-ad/src/eager/ops.rs:373` | `<tenferro_ad::eager::EagerTensor>::nary_op_in_session` |

### tracked − untracked, 8T: `tracked_t8` 3.447 − `untracked_t8` 0.641 = 2.806 µs

Parsed decomposition: positive 2.949 µs, negative -0.047 µs, net 2.901 µs (non-reconciling: the tracked attribution total exceeds the 2.806 µs measured gap by 0.095 µs because of duplicate symbol/srcline entries; see the method note above).

**By named function** (positive contributors until ≥80% of the gap; dominant file:line shown):

| delta µs | share A | share B | cum / gap | function | dominant file:line |
|---:|---:|---:|---:|---|---|
| +0.3785 | 13.47% | 13.39% | 13.5% | `__memmove_avx512_unaligned_erms` | `../sysdeps/x86_64/multiarch/memmove-vec-unaligned-erms.S:490` |
| +0.1644 | 4.78% | 0.06% | 19.3% | `_int_malloc` | `./malloc/malloc.c:4487` |
| +0.1324 | 3.84% | 0.00% | 24.1% | `tenferro_ad::eager::variants::backward_by_variants` | `rustc/core/src/mem/mod.rs:977` |
| +0.0760 | 2.79% | 3.15% | 26.8% | `_int_free` | `./malloc/malloc.c:4644` |
| +0.0758 | 2.20% | 0.00% | 29.5% | `<std::hash::random::RandomState as core::hash::BuildHasher>::hash_one::<&usize>` | `rustc/core/src/intrinsics/mod.rs:2142` |
| +0.0755 | 2.19% | 0.00% | 32.2% | `<tenferro_runtime::runtime::contract::signature::InputSignature>::matches_reads` | `rustc/core/src/iter/adapters/zip.rs:300` |
| +0.0652 | 2.02% | 0.70% | 34.5% | `<tenferro_tensor_core::layout::TensorLayout>::from_stored_compact_col_major` | `tenferro-rs/crates/tenferro-tensor-core/src/layout.rs:244` |
| +0.0641 | 1.86% | 0.00% | 36.8% | `tenferro_runtime::runtime::machinery::execution::execute_light_instruction` | `rustc/core/src/result.rs:2177` |
| +0.0627 | 1.82% | 0.00% | 39.0% | `<tenferro_tensor::types::TypedTensor<f32>>::backend_family` | `tenferro-rs/crates/tenferro-tensor-core/src/layout.rs:249` |
| +0.0596 | 1.73% | 0.00% | 41.1% | `tenferro_cpu::light_kernel::exec_binary_zip::<f32, tenferro_cpu::light_kernel::MulF32>` | `tenferro-rs/crates/tenferro-cpu/src/light_kernel.rs:1332` |
| +0.0554 | 1.85% | 1.30% | 43.1% | `tenferro_tensor_core::col_major_strides` | `tenferro-rs/crates/tenferro-tensor-core/src/lib.rs:357` |
| +0.0534 | 1.55% | 0.00% | 45.0% | `tenferro_runtime::runtime::machinery::execution::collect_outputs` | `tenferro-rs/crates/tenferro-runtime/src/runtime/machinery/execution.rs:0` |
| +0.0480 | 1.47% | 0.42% | 46.7% | `malloc` | `./malloc/malloc.c:3334` |
| +0.0472 | 1.38% | 0.06% | 48.4% | `_int_free_merge_chunk` | `./malloc/malloc.c:4665` |
| +0.0424 | 1.23% | 0.00% | 49.9% | `<std::hash::random::RandomState as core::hash::BuildHasher>::hash_one::<&(usize, u8)>` | `rustc/core/src/intrinsics/mod.rs:2142` |
| +0.0421 | 1.22% | 0.00% | 51.4% | `<core::hash::sip::Hasher<core::hash::sip::Sip13Rounds> as core::hash::Hasher>::write` | `rustc/core/src/hash/sip.rs:0` |
| +0.0410 | 1.19% | 0.01% | 52.9% | `unlink_chunk.isra.0` | `./malloc/malloc.c:1620` |
| +0.0407 | 1.18% | 0.00% | 54.3% | `tenferro_ad::eager::residuals::finish_residuals` | `tenferro-rs/crates/tenferro-ad/src/eager/residuals.rs:282` |
| +0.0369 | 1.07% | 0.00% | 55.6% | `malloc_consolidate` | `./malloc/malloc.c:4881` |
| +0.0323 | 1.28% | 1.84% | 56.8% | `<tenferro_tensor::types::TypedTensor<num_complex::Complex<f64>>>::physical_layout` | `rustc/core/src/result.rs:0` |

Top negative offsets (functions):

| delta µs | share A | share B | function | dominant file:line |
|---:|---:|---:|---|---|
| -0.0069 | 1.03% | 6.62% | `tenferro_cpu::analytic::typed_unary_view_tensor_with_pool::<...>` | `rustc/core/src/result.rs:2177` |
| -0.0053 | 0.84% | 5.34% | `strided_view::injectivity::interleaved_block` | `rustc/core/src/num/uint_macros.rs:3242` |
| -0.0047 | 0.00% | 0.73% | `perf_issue_case::latency_exp_chain::run::{closure#1}::{closure#0}` | `rustc/core/src/result.rs:0` |
| -0.0045 | 0.06% | 1.03% | `<tenferro_ops::std_tensor_op::StdTensorOp as computegraph::traits::GraphOperation>::input_count` | `tenferro-rs/crates/tenferro-internal-ops/src/std_tensor_op.rs:553` |
| -0.0041 | 0.36% | 2.58% | `<tenferro_cpu::engine::CpuEngine as tenferro_tensor::backend::TensorAnalytic>::exp_read` | `tenferro-rs/crates/tenferro-cpu/src/exec_session.rs:291` |
| -0.0041 | 0.66% | 4.19% | `strided_basic::map_view::map_into_uninit_with_kernel::<...>` | `cargo/strided-basic-0.18.0/src/map_view.rs:1465` |

**By file:line** (positive contributors until ≥80% of the gap):

| delta µs | share A | share B | cum / gap | file:line | dominant function |
|---:|---:|---:|---:|---|---|
| +0.1417 | 4.71% | 3.22% | 5.1% | `rustc/core/src/ptr/mod.rs:848` | `core::ptr::drop_glue::<tenferro_ops::std_tensor_op::StdTensorOp>` |
| +0.0474 | 1.39% | 0.08% | 6.7% | `tenferro-rs/crates/tenferro-tensor-core/src/lib.rs:357` | `tenferro_tensor_core::col_major_strides` |
| +0.0424 | 1.27% | 0.21% | 8.3% | `??:0` | `[kernel A]` |
| +0.0393 | 1.14% | 0.00% | 9.7% | `rustc/core/src/intrinsics/mod.rs:2142` | `<std::hash::random::RandomState as core::hash::BuildHasher>::hash_one::<&usize>` |
| +0.0334 | 1.43% | 2.48% | 10.8% | `rustc/core/src/result.rs:2177` | `tenferro_runtime::runtime::machinery::execution::execute_light_instruction` |
| +0.0254 | 0.79% | 0.28% | 11.7% | `../sysdeps/x86_64/multiarch/memmove-vec-unaligned-erms.S:490` | `__memmove_avx512_unaligned_erms` |
| +0.0246 | 0.76% | 0.25% | 12.6% | `../sysdeps/x86_64/multiarch/memmove-vec-unaligned-erms.S:491` | `__memmove_avx512_unaligned_erms` |
| +0.0241 | 0.70% | 0.00% | 13.5% | `rustc/core/src/num/uint_macros.rs:2682` | `<std::hash::random::RandomState as core::hash::BuildHasher>::hash_one::<&usize>` |
| +0.0228 | 0.66% | 0.00% | 14.3% | `tenferro-rs/crates/tenferro-runtime/src/runtime/machinery/execution.rs:0` | `tenferro_runtime::runtime::machinery::execution::collect_outputs` |
| +0.0227 | 1.08% | 2.26% | 15.1% | `rustc/core/src/result.rs:0` | `<tenferro_tensor::types::TypedTensor<num_complex::Complex<f64>>>::physical_layout` |
| +0.0222 | 0.66% | 0.08% | 15.9% | `rustc/alloc/src/raw_vec/mod.rs:0` | `<alloc::raw_vec::RawVecInner>::try_allocate_in` |
| +0.0220 | 0.73% | 0.49% | 16.7% | `rustc/core/src/ptr/mod.rs:1966` | `<alloc::vec::into_iter::IntoIter<core::option::Option<tenferro_tensor::types::TensorRead>> as core::iter::traits::iterator::Iterator>::try_fold::<...>` |
| +0.0211 | 0.70% | 0.48% | 17.4% | `../sysdeps/x86_64/multiarch/memmove-vec-unaligned-erms.S:489` | `__memmove_avx512_unaligned_erms` |
| +0.0185 | 0.59% | 0.29% | 18.1% | `rustc/core/src/ptr/mod.rs:1758` | `<alloc::vec::into_iter::IntoIter<core::option::Option<tenferro_tensor::types::TensorRead>> as core::iter::traits::iterator::Iterator>::try_fold::<...>` |
| +0.0168 | 0.54% | 0.28% | 18.7% | `cargo/tinyvec-1.13.3/src/tinyvec.rs:565` | `<tinyvec::tinyvec::TinyVec<[isize; 8]>>::reserve` |
| +0.0167 | 0.64% | 0.84% | 19.3% | `rustc/core/src/slice/iter/macros.rs:0` | `tenferro_ad::eager::variants::backward_by_variants` |
| +0.0160 | 0.59% | 0.67% | 19.9% | `cargo/tinyvec-1.13.3/src/tinyvec.rs:1584` | `<tinyvec::tinyvec::TinyVec<[usize; 8]> as core::iter::traits::collect::FromIterator<usize>>::from_iter::<...>` |
| +0.0155 | 0.46% | 0.05% | 20.4% | `rustc/core/src/option.rs:1366` | `tenferro_runtime::runtime::machinery::execution::execute_light_instruction` |
| +0.0152 | 0.50% | 0.31% | 21.0% | `tenferro-rs/crates/tenferro-tensor/src/memory.rs:146` | `<tenferro_tensor::memory::Placement as core::clone::Clone>::clone` |
| +0.0145 | 0.44% | 0.10% | 21.5% | `../sysdeps/x86_64/multiarch/memmove-vec-unaligned-erms.S:499` | `__memmove_avx512_unaligned_erms` |

Line-level contributors are diffuse: 20 positive file:line rows total 0.603 µs (21.5% of the gap); the complete list is in the raw `perf_symbol_srcline.txt` report.

Top negative file:line offsets:

| delta µs | share A | share B | file:line | dominant function |
|---:|---:|---:|---|---|
| -0.0098 | 0.04% | 1.74% | `tenferro-rs/crates/tenferro-ad/src/eager/ops.rs:340` | `<tenferro_ad::eager::EagerTensor>::nary_op_in_session` |
| -0.0035 | 0.00% | 0.55% | `tenferro-rs/crates/tenferro-ad/src/eager/ops.rs:373` | `<tenferro_ad::eager::EagerTensor>::nary_op_in_session` |
| -0.0035 | 0.03% | 0.71% | `tenferro-rs/crates/tenferro-internal-ops/src/std_tensor_op.rs:553` | `<tenferro_ops::std_tensor_op::StdTensorOp as computegraph::traits::GraphOperation>::input_count` |
| -0.0034 | 0.00% | 0.53% | `tenferro-rs/crates/tenferro-ad/src/eager/ops.rs:388` | `<tenferro_ad::eager::EagerTensor>::nary_op_in_session` |
| -0.0026 | 0.16% | 1.26% | `cargo/strided-view-0.18.0/src/view.rs:132` | `<strided_view::view::StridedViewMut<core::mem::maybe_uninit::MaybeUninit<f32>>>::from_meta` |

## Notes on the attribution

- The untracked − compute-only gap at both 1T and 8T is dominated by the eager envelope: `EagerTensor::nary_op_in_session` (`tenferro-ad/src/eager/ops.rs:340,373,388,421` and result unwrapping), extra `memmove` copies of result/retained tensors, `_int_free`/malloc work around `RetentionContainer`/`RetainedValue`, `exec_standard_op_on_tensor_reads_in_session` (`eager_exec.rs:372,679`), and `StdTensorOp::input_count` (`std_tensor_op.rs:553`). The compute kernel (`typed_unary_view_tensor_with_pool`, `exp_read_with_pool`, `exec_session.rs`) is correspondingly a slightly smaller share of the untracked arm.
- The compute-only 8T − 1T difference on pin `52861eea` is only +0.018 µs: the profile differences are small redistribution among shape/layout/injectivity bookkeeping and `analytic.rs:354/377` around the exp kernel, not a thread-pool or synchronization cost. Individual lines each contribute <16% and the sign flips in the negative offsets; this is near measurement noise, not a reproduced 0.28 µs gap.
- The tracked − untracked gap is spread across the backward/runtime machinery: `backward_by_variants`, `_int_malloc`/`_int_free`/`memmove` from graph recording and residuals, `execute_light_instruction`, `InputSignature::matches_reads`, `hash_one`, and `exec_binary_zip` for the backward mul. It is diffuse (line-level 80% coverage needs ~350 lines at 1T/8T), so the table above lists the top 20 named functions; the full sorted picture is the raw `perf_symbol_srcline.txt` and `perf_symbols.txt`.
- Raw unresolved kernel addresses are kept only in the raw `perf_symbol_srcline.txt` artifacts; this report labels such entries neutrally (for example `[kernel A]`).
- This report records the measurements; it does not claim the gaps were fixed or that the old #3082 numbers reproduce on the current pin.

