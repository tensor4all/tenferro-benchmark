//! Released route (tenferro 0.19.1 from crates.io, eager concrete call) above
//! the same bare `tlinalg` call as the one-route linalg gate (#3500, p403.3).
//!
//! Same protocol as crates/tenferro-one-route-linalg/examples/cpu_overhead_gate.rs:
//! one process, one thread, release build, baseline target features, 30 blocks
//! with alternating order, median of the 30 paired differences, bare-vs-bare
//! control, allocations counted. Both arms use the same input matrix.

use std::{
    alloc::{GlobalAlloc, Layout as AllocLayout, System},
    hint::black_box,
    mem::MaybeUninit,
    sync::atomic::{AtomicUsize, Ordering},
    time::Instant,
};
use strided_view::RawStridedRef;
use tcontract_exec::Exec;
use tenferro_cpu::CpuEngine;
use tenferro_linalg::LinalgOps;
use tenferro_tensor::Tensor;

struct Counting;
static ALLOCATIONS: AtomicUsize = AtomicUsize::new(0);

// SAFETY: every request is forwarded unchanged to the system allocator.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: AllocLayout) -> *mut u8 {
        ALLOCATIONS.fetch_add(1, Ordering::Relaxed);
        unsafe { System.alloc(layout) }
    }
    unsafe fn dealloc(&self, ptr: *mut u8, layout: AllocLayout) {
        unsafe { System.dealloc(ptr, layout) }
    }
}

#[global_allocator]
static GLOBAL: Counting = Counting;

const BLOCKS: usize = 30;

fn output(len: usize) -> Vec<MaybeUninit<f64>> {
    let mut values = Vec::with_capacity(len);
    // SAFETY: `MaybeUninit` needs no initialisation.
    unsafe { values.set_len(len) };
    values
}

fn workspace(bytes: usize) -> Vec<MaybeUninit<u8>> {
    vec![MaybeUninit::uninit(); bytes]
}

/// Mean nanoseconds of one call.
fn time(calls: usize, f: &mut dyn FnMut()) -> f64 {
    let start = Instant::now();
    for _ in 0..calls {
        f();
    }
    start.elapsed().as_nanos() as f64 / calls as f64
}

fn median(mut values: Vec<f64>) -> f64 {
    values.sort_by(f64::total_cmp);
    (values[(values.len() - 1) / 2] + values[values.len() / 2]) / 2.0
}

fn allocations(f: &mut dyn FnMut()) -> usize {
    let before = ALLOCATIONS.load(Ordering::Relaxed);
    f();
    ALLOCATIONS.load(Ordering::Relaxed) - before
}

fn row(name: &str, ours: &mut dyn FnMut(), bare: &mut dyn FnMut()) -> String {
    for _ in 0..200 {
        ours();
        bare();
    }
    // About a millisecond for each sample.
    let calls = (1e6 / time(200, bare)).clamp(5.0, 5000.0) as usize;
    let (mut difference, mut control) = (Vec::new(), Vec::new());
    let (mut all_ours, mut all_bare) = (Vec::new(), Vec::new());
    for block in 0..BLOCKS {
        let (a, b) = if block % 2 == 0 {
            let a = time(calls, ours);
            (a, time(calls, bare))
        } else {
            let b = time(calls, bare);
            (time(calls, ours), b)
        };
        let (c, d) = (time(calls, bare), time(calls, bare));
        println!("RAW {name} block={block} ours={a:.1} bare={b:.1} control={c:.1} {d:.1}");
        difference.push(a - b);
        control.push((c - d).abs());
        all_ours.push(a);
        all_bare.push(b);
    }
    let (difference, control) = (median(difference), median(control));
    let (ours_ns, bare_ns) = (median(all_ours), median(all_bare));
    let valid = control <= (0.1 * bare_ns).max(5.0);
    let (a, b) = (allocations(ours), allocations(bare));
    format!(
        "SUMMARY {name} calls={calls} ours={ours_ns:.1} bare={bare_ns:.1} \
         difference={difference:.1} control={control:.1} valid={valid} \
         allocations={a} bare_allocations={b} limit=None verdict=REPORT"
    )
}

/// Symmetric, positive definite, and not diagonal (same input as the gate).
fn matrix(n: usize) -> Vec<f64> {
    (0..n * n)
        .map(|k| {
            let (i, j) = (k % n, k / n);
            let shift = if i == j { n as f64 } else { 0.0 };
            shift + 1.0 / (1 + i + j) as f64
        })
        .collect()
}

fn svd(n: usize) -> String {
    let values = matrix(n);
    let a = Tensor::from_vec_col_major(vec![n, n], values.clone()).unwrap();
    let mut engine = CpuEngine::serial();
    let mut ours = || {
        let r = black_box(&a).svd(&mut engine).unwrap();
        black_box(r);
    };
    let bytes = tlinalg::svd::svd_workspace::<f64>(n, n, false, 1, &Exec::serial()).unwrap();
    let mut work = workspace(bytes);
    let mut bare = || {
        let (dims, strides) = ([n, n], [1, n as isize]);
        let a = RawStridedRef::new(black_box(&values), &dims, &strides, 0).unwrap();
        let (mut u, mut s, mut vh) = (output(n * n), output(n), output(n * n));
        tlinalg::svd::svd_into(
            tlinalg::Op::Svd,
            a,
            false,
            &mut u,
            &mut s,
            &mut vh,
            &mut work,
            &mut Exec::serial(),
        )
        .unwrap();
        black_box((u, s, vh));
    };
    row(&format!("svd n={n}"), &mut ours, &mut bare)
}

fn cholesky(n: usize) -> String {
    let values = matrix(n);
    let a = Tensor::from_vec_col_major(vec![n, n], values.clone()).unwrap();
    let mut engine = CpuEngine::serial();
    let mut ours = || {
        let y = black_box(&a).cholesky(&mut engine).unwrap();
        black_box(y);
    };
    let bytes = tlinalg::cholesky::cholesky_workspace::<f64>(n, 1, &Exec::serial()).unwrap();
    let mut work = workspace(bytes);
    let mut bare = || {
        let (dims, strides) = ([n, n], [1, n as isize]);
        let a = RawStridedRef::new(black_box(&values), &dims, &strides, 0).unwrap();
        let mut l = output(n * n);
        let exec = &mut Exec::serial();
        tlinalg::cholesky::cholesky_into(tlinalg::Op::Cholesky, a, &mut l, &mut work, exec)
            .unwrap();
        black_box(l);
    };
    row(&format!("cholesky n={n}"), &mut ours, &mut bare)
}

fn main() {
    let rows = [
        svd(2),
        svd(8),
        svd(32),
        cholesky(2),
        cholesky(8),
        cholesky(32),
    ];
    println!("DECISION");
    for row in rows {
        println!("{row}");
    }
}
