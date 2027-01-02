//! Probe for tensor4all/threadteam-rs#157 at 8d024f6d (pin once per Team,
//! non-blocking pre-wake on team entry), against its base 858b2908.
//!
//! Modes:
//!   qr <width> <gap_ms> <launches> [full|split8422]
//!   qrfirst <width> <gap_ms> <trials>
//!   gemm <threads> <n> <gap_ms> <launches>
//!   narrow <wide> <narrow>
//!   dot <threads>
//!   open <threads> <gap_ms> <samples> <warmup>
//!
//! Output: TSV rows on stdout, one row per line, 20 columns:
//! arm cell row kind threads variant n index value unit p05 p95 min max moved bin_sha host mhz nproc extra

use std::hint::black_box;
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};
use std::time::{Duration, Instant};

use colmat::{Mat, Par};
use tenferro_cpu::CpuEngine;
use tenferro_tensor::{
    Complex64, DotGeneralConfig, Tensor, TensorDot, TensorRead, TensorWrite,
};
use threadteam::{Pool, Team};

struct Ctx {
    arm: String,
    cell: String,
    sha: String,
    host: String,
    nproc: usize,
    tag: String,
}

fn hostname() -> String {
    std::fs::read_to_string("/proc/sys/kernel/hostname")
        .unwrap_or_else(|_| "unknown".to_string())
        .trim()
        .to_string()
}

fn nproc() -> usize {
    std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(0)
}

fn mhz_now() -> f64 {
    let c = cpu();
    if c >= 0 {
        if let Ok(s) = std::fs::read_to_string(format!(
            "/sys/devices/system/cpu/cpu{c}/cpufreq/scaling_cur_freq"
        )) {
            if let Ok(khz) = s.trim().parse::<f64>() {
                return khz / 1000.0;
            }
        }
    }
    let s = std::fs::read_to_string("/proc/cpuinfo").unwrap_or_default();
    let v: Vec<f64> = s
        .lines()
        .filter_map(|l| {
            let l = l.trim();
            l.strip_prefix("cpu MHz")
                .and_then(|r| r.split(':').nth(1))
                .and_then(|x| x.trim().parse::<f64>().ok())
        })
        .collect();
    v.into_iter().fold(0.0, f64::max)
}

fn cpu() -> i32 {
    #[cfg(target_os = "linux")]
    unsafe {
        libc::sched_getcpu()
    }
    #[cfg(not(target_os = "linux"))]
    {
        -1
    }
}

fn opt(v: Option<f64>) -> String {
    match v {
        Some(x) => format!("{x:.3}"),
        None => "-".to_string(),
    }
}

fn opt_u(v: Option<usize>) -> String {
    match v {
        Some(x) => x.to_string(),
        None => "-".to_string(),
    }
}

#[allow(clippy::too_many_arguments)]
fn emit(
    ctx: &Ctx,
    row: &str,
    kind: &str,
    threads: usize,
    variant: &str,
    n: usize,
    index: Option<usize>,
    value: f64,
    unit: &str,
    p05: Option<f64>,
    p95: Option<f64>,
    min: Option<f64>,
    max: Option<f64>,
    moved: Option<usize>,
    extra: &str,
) {
    let variant = if ctx.tag.is_empty() {
        variant.to_string()
    } else {
        format!("{variant}_{}", ctx.tag)
    };
    println!(
        "{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{:.3}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{:.1}\t{}\t{}",
        ctx.arm,
        ctx.cell,
        row,
        kind,
        threads,
        variant,
        n,
        opt_u(index),
        value,
        unit,
        opt(p05),
        opt(p95),
        opt(min),
        opt(max),
        opt_u(moved),
        ctx.sha,
        ctx.host,
        mhz_now(),
        ctx.nproc,
        extra
    );
}

#[derive(Clone, Copy)]
struct Stats {
    median: f64,
    p05: f64,
    p95: f64,
    min: f64,
    max: f64,
}

fn quantiles(v: &[f64]) -> Stats {
    let mut s = v.to_vec();
    s.sort_by(f64::total_cmp);
    let q = |p: f64| s[((s.len() - 1) as f64 * p).round() as usize];
    Stats {
        median: q(0.5),
        p05: q(0.05),
        p95: q(0.95),
        min: s[0],
        max: s[s.len() - 1],
    }
}

#[allow(clippy::too_many_arguments)]
fn emit_stats(
    ctx: &Ctx,
    row: &str,
    threads: usize,
    variant: &str,
    n: usize,
    st: &Stats,
    unit: &str,
    moved: usize,
    extra: &str,
) {
    emit(
        ctx,
        row,
        "summary",
        threads,
        variant,
        n,
        None,
        st.median,
        unit,
        Some(st.p05),
        Some(st.p95),
        Some(st.min),
        Some(st.max),
        Some(moved),
        extra,
    );
}

fn team(threads: usize) -> Team {
    Pool::builder()
        .threads(threads)
        .acquire_timeout(Duration::from_secs(30))
        .build()
        .unwrap()
        .into_team(threads)
        .expect("an idle pool")
}

/// Nanoseconds per call over `samples` samples of `calls` calls, after a warm-up.
fn time_fn_k(mut f: impl FnMut(), warmup: usize, samples: usize, calls: usize) -> Stats {
    for _ in 0..warmup {
        f();
    }
    let v: Vec<f64> = (0..samples)
        .map(|_| {
            let t = Instant::now();
            for _ in 0..calls {
                f();
            }
            t.elapsed().as_nanos() as f64 / calls as f64
        })
        .collect();
    quantiles(&v)
}

// ---------------------------------------------------------------------------
// GEMM 64..2048 (blocked f64 kernel from threadteam benches/pin_once.rs)

fn gemm_rows(n: usize, a: &[f64], b: &[f64], c: &mut [f64], first: usize) {
    const BLOCK: usize = 64;
    c.fill(0.0);
    for kb in (0..n).step_by(BLOCK) {
        for jb in (0..n).step_by(BLOCK) {
            let je = (jb + BLOCK).min(n);
            for (i, row) in c.chunks_exact_mut(n).enumerate() {
                let a = &a[(first + i) * n..][..n];
                for (k, &x) in a.iter().enumerate().take((kb + BLOCK).min(n)).skip(kb) {
                    let b = &b[k * n + jb..k * n + je];
                    for (y, &z) in row[jb..je].iter_mut().zip(b) {
                        *y += x * z;
                    }
                }
            }
        }
    }
}

fn gemm_cell(ctx: &Ctx, threads: usize, n: usize, gap_ms: u64, launches: usize) {
    let team = team(threads);
    let a: Vec<f64> = (0..n * n).map(|i| (i % 17) as f64 * 0.25).collect();
    let b: Vec<f64> = (0..n * n).map(|i| (i % 13) as f64 * 0.5).collect();
    let mut c = vec![0.0; n * n];
    let moved = AtomicUsize::new(0);
    let gap = Duration::from_millis(gap_ms);
    let mut vals = Vec::with_capacity(launches);
    let variant = format!("n{n}_gap{gap_ms}");
    for idx in 0..launches {
        if gap_ms > 0 {
            std::thread::sleep(gap);
        }
        let before_cpu = cpu();
        let share = n.div_ceil(threads);
        let mut parts: Vec<&mut [f64]> = c.chunks_mut(share * n).collect();
        let t = Instant::now();
        team.exec(threads)
            .fork_sized_slots(&vec![1; threads], &mut parts, |k, part, _| {
                let before = cpu();
                gemm_rows(n, &a, &b, part, k * share);
                if k == 0 && cpu() != before {
                    moved.fetch_add(1, Relaxed);
                }
            })
            .unwrap();
        let us = t.elapsed().as_nanos() as f64 / 1000.0;
        let after_cpu = cpu();
        let mv = usize::from(after_cpu != before_cpu);
        if mv == 1 {
            moved.fetch_add(1, Relaxed);
        }
        vals.push(us);
        let extra = format!("cpu_before={before_cpu};cpu_after={after_cpu}");
        emit(
            ctx,
            "gemm",
            "raw",
            threads,
            &variant,
            launches,
            Some(idx),
            us,
            "us",
            None,
            None,
            None,
            None,
            Some(mv),
            &extra,
        );
    }
    black_box(&c);
    let st = quantiles(&vals);
    emit_stats(ctx, "gemm", threads, &variant, launches, &st, "us", moved.load(Relaxed), "");
    drop(team);
}

// ---------------------------------------------------------------------------
// colmat QR 256 with a gap before each call, full width

fn qr_cell(ctx: &Ctx, width: usize, gap_ms: u64, launches: usize) {
    let team = team(width);
    let mats: Vec<Mat<f64>> = (0..1)
        .map(|k| Mat::from_fn(256, 256, |i, j| ((i * 7 + j * 13 + k * 3) % 19) as f64 * 0.25))
        .collect();
    let moved = AtomicUsize::new(0);
    let gap = Duration::from_millis(gap_ms);
    let variant = format!("n256_gap{gap_ms}");
    // warm-up
    {
        let mut exec = team.exec(width);
        exec.team(|t| {
            let qr = mats[0].as_ref().qr(Par::Team(t));
            black_box(&qr);
        })
        .unwrap();
    }
    let mut vals = Vec::with_capacity(launches);
    for idx in 0..launches {
        if gap_ms > 0 {
            std::thread::sleep(gap);
        }
        let before_cpu = cpu();
        let t = Instant::now();
        let mut exec = team.exec(width);
        exec.team(|t| {
            let qr = mats[0].as_ref().qr(Par::Team(t));
            black_box(&qr);
        })
        .unwrap();
        let us = t.elapsed().as_nanos() as f64 / 1000.0;
        let after_cpu = cpu();
        let mv = usize::from(after_cpu != before_cpu);
        if mv == 1 {
            moved.fetch_add(1, Relaxed);
        }
        vals.push(us);
        let extra = format!("cpu_before={before_cpu};cpu_after={after_cpu}");
        emit(
            ctx,
            "qr",
            "raw",
            width,
            &variant,
            launches,
            Some(idx),
            us,
            "us",
            None,
            None,
            None,
            None,
            Some(mv),
            &extra,
        );
    }
    let st = quantiles(&vals);
    emit_stats(ctx, "qr", width, &variant, launches, &st, "us", moved.load(Relaxed), "");
    drop(team);
}

// ---------------------------------------------------------------------------
// First QR call after a gap on a fresh Team: one warm-up call, sleep(gap),
// then time exactly one call; repeated `trials` times, each trial on a new Team
// (the state of launch index 0 of qr_cell, repeated).

fn qr_first_cell(ctx: &Ctx, width: usize, gap_ms: u64, trials: usize) {
    let mats: Vec<Mat<f64>> = (0..1)
        .map(|k| Mat::from_fn(256, 256, |i, j| ((i * 7 + j * 13 + k * 3) % 19) as f64 * 0.25))
        .collect();
    let gap = Duration::from_millis(gap_ms);
    let variant = format!("n256_gap{gap_ms}");
    let moved = AtomicUsize::new(0);
    let mut vals = Vec::with_capacity(trials);
    for idx in 0..trials {
        let team = team(width);
        // untimed warm-up on the fresh Team, as the first call of qr_cell
        {
            let mut exec = team.exec(width);
            exec.team(|t| {
                let qr = mats[0].as_ref().qr(Par::Team(t));
                black_box(&qr);
            })
            .unwrap();
        }
        if gap_ms > 0 {
            std::thread::sleep(gap);
        }
        let before_cpu = cpu();
        let t = Instant::now();
        let us = {
            let mut exec = team.exec(width);
            exec.team(|t| {
                let qr = mats[0].as_ref().qr(Par::Team(t));
                black_box(&qr);
            })
            .unwrap();
            t.elapsed().as_nanos() as f64 / 1000.0
        };
        let after_cpu = cpu();
        let mv = usize::from(after_cpu != before_cpu);
        if mv == 1 {
            moved.fetch_add(1, Relaxed);
        }
        vals.push(us);
        let extra = format!("cpu_before={before_cpu};cpu_after={after_cpu};trial={idx}");
        emit(
            ctx,
            "qr_first",
            "raw",
            width,
            &variant,
            trials,
            Some(idx),
            us,
            "us",
            None,
            None,
            None,
            None,
            Some(mv),
            &extra,
        );
        drop(team);
    }
    let st = quantiles(&vals);
    emit_stats(
        ctx,
        "qr_first",
        width,
        &variant,
        trials,
        &st,
        "us",
        moved.load(Relaxed),
        "fresh_team_per_trial",
    );
}

// ---------------------------------------------------------------------------
// Wake-up cell: the `open` bench of threadteam benches/pin_once.rs. A scope
// after a gap of sleep whose sections widen (2, 4, .. threads participants,
// about 20 us of work each, 10 us by the leader before each).

fn open_cell(ctx: &Ctx, threads: usize, gap_ms: u64, samples: usize, warmup: usize) {
    fn work(us: u64) {
        let t = Instant::now();
        while t.elapsed() < Duration::from_micros(us) {
            std::hint::spin_loop();
        }
    }
    let team = team(threads);
    let gap = Duration::from_millis(gap_ms);
    let variant = format!("open_gap{gap_ms}ms");
    let once = || -> f64 {
        if gap_ms > 0 {
            std::thread::sleep(gap);
        }
        let t = Instant::now();
        team.exec(threads)
            .team(|mut scope| {
                let mut width = 2;
                while width <= threads {
                    work(10);
                    scope
                        .reborrow()
                        .split(&[width], |_, child| child.run(|_, _| work(20)))
                        .unwrap();
                    width *= 2;
                }
            })
            .unwrap();
        t.elapsed().as_nanos() as f64 / 1000.0
    };
    for _ in 0..warmup {
        black_box(once());
    }
    let mut vals = Vec::with_capacity(samples);
    for idx in 0..samples {
        let us = once();
        vals.push(us);
        let extra = format!("gap_ms={gap_ms};widths=2..{threads}");
        emit(
            ctx,
            "open",
            "raw",
            threads,
            &variant,
            samples,
            Some(idx),
            us,
            "us",
            None,
            None,
            None,
            None,
            None,
            &extra,
        );
    }
    let st = quantiles(&vals);
    let extra = format!("gap_ms={gap_ms};widths=2..{threads}");
    emit_stats(ctx, "open", threads, &variant, samples, &st, "us", 0, &extra);
}

// ---------------------------------------------------------------------------
// Narrow team scopes opened often on a wider Team (fresh narrow token each call)

fn narrow_cell(ctx: &Ctx, wide: usize, narrow: usize) {
    let team = team(wide);
    let st = time_fn_k(
        || {
            let mut exec = team.exec(narrow);
            exec.team(|t| {
                t.run(|i, _| {
                    black_box(i);
                });
            })
            .unwrap();
        },
        2000,
        201,
        200,
    );
    let variant = format!("wide{wide}_narrow{narrow}");
    emit_stats(
        ctx,
        "narrow",
        wide,
        &variant,
        200,
        &st,
        "ns",
        0,
        &format!("wide={wide};narrow={narrow}"),
    );
    drop(team);
}

// ---------------------------------------------------------------------------
// tenferro 0.19.1 dot_general_into, (400x12)(12x4) c64, fresh token per call

fn dot_cell(ctx: &Ctx, threads: usize) {
    let engine = if threads <= 1 {
        CpuEngine::serial()
    } else {
        let pool = Pool::builder()
            .threads(threads)
            .acquire_timeout(Duration::from_secs(30))
            .build()
            .unwrap();
        CpuEngine::try_new(pool).expect("failed to reserve threadteam team")
    };
    let mut engine = engine;
    let (m, k, n) = (400usize, 12usize, 4usize);
    let a_data: Vec<Complex64> = (0..m * k)
        .map(|i| {
            let re = ((i * 7 + 3) % 19) as f64 * 0.125 - 1.0;
            let im = ((i * 5 + 1) % 13) as f64 * 0.0625 - 0.25;
            Complex64::new(re, im)
        })
        .collect();
    let b_data: Vec<Complex64> = (0..k * n)
        .map(|i| {
            let re = ((i * 11 + 5) % 17) as f64 * 0.125 - 0.5;
            let im = ((i * 3 + 2) % 7) as f64 * 0.0625 - 0.125;
            Complex64::new(re, im)
        })
        .collect();
    let c_data = vec![Complex64::new(0.0, 0.0); m * n];
    let a = Tensor::from_vec_col_major(vec![m, k], a_data).unwrap();
    let b = Tensor::from_vec_col_major(vec![k, n], b_data).unwrap();
    let mut c = Tensor::from_vec_col_major(vec![m, n], c_data).unwrap();
    let cfg = DotGeneralConfig {
        lhs_contracting_dims: [1].as_slice().into(),
        rhs_contracting_dims: [0].as_slice().into(),
        lhs_batch_dims: [].as_slice().into(),
        rhs_batch_dims: [].as_slice().into(),
    };
    let st = time_fn_k(
        || {
            engine
                .dot_general_read_into(
                    TensorRead::from_tensor(&a),
                    TensorRead::from_tensor(&b),
                    &cfg,
                    TensorWrite::from_tensor(&mut c),
                )
                .expect("dot_general_read_into failed");
        },
        2000,
        201,
        200,
    );
    let out = c.as_slice::<Complex64>().unwrap();
    assert!(out.iter().all(|z| z.re.is_finite() && z.im.is_finite()));
    let variant = format!("c64_400x12x4");
    emit_stats(
        ctx,
        "dot_general_into",
        threads,
        &variant,
        200,
        &st,
        "ns",
        0,
        &format!("shape=400x12x4;dtype=c64;threads={threads};engine=tenferro-cpu-0.19.1"),
    );
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut arm = String::new();
    let mut cell = String::new();
    let mut sha = String::new();
    let mut tag = String::new();
    let mut rest: Vec<String> = Vec::new();
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--arm" => {
                arm = args.get(i + 1).cloned().unwrap_or_default();
                i += 2;
            }
            "--cell" => {
                cell = args.get(i + 1).cloned().unwrap_or_default();
                i += 2;
            }
            "--sha" => {
                sha = args.get(i + 1).cloned().unwrap_or_default();
                i += 2;
            }
            "--tag" => {
                tag = args.get(i + 1).cloned().unwrap_or_default();
                i += 2;
            }
            a => {
                rest.push(a.to_string());
                i += 1;
            }
        }
    }
    let ctx = Ctx {
        arm,
        cell,
        sha,
        host: hostname(),
        nproc: nproc(),
        tag,
    };
    let sarg = |idx: usize, def: &str| rest.get(idx).cloned().unwrap_or_else(|| def.to_string());
    let uarg = |idx: usize, def: usize| {
        rest.get(idx)
            .and_then(|s| s.parse::<usize>().ok())
            .unwrap_or(def)
    };
    match rest.first().map(String::as_str) {
        Some("gemm") => {
            let threads = uarg(1, 2);
            let n = uarg(2, 512);
            let gap = uarg(3, 0) as u64;
            let launches = uarg(4, 21);
            gemm_cell(&ctx, threads, n, gap, launches);
        }
        Some("qr") => {
            let width = uarg(1, 8);
            let gap = uarg(2, 20) as u64;
            let launches = uarg(3, 25);
            let _variant = sarg(4, "full");
            qr_cell(&ctx, width, gap, launches);
        }
        Some("qrfirst") => {
            let width = uarg(1, 8);
            let gap = uarg(2, 20) as u64;
            let trials = uarg(3, 50);
            qr_first_cell(&ctx, width, gap, trials);
        }
        Some("narrow") => {
            let wide = uarg(1, 16);
            let narrow = uarg(2, 2);
            narrow_cell(&ctx, wide, narrow);
        }
        Some("dot") => {
            let threads = uarg(1, 4);
            dot_cell(&ctx, threads);
        }
        Some("open") => {
            let threads = uarg(1, 8);
            let gap = uarg(2, 20) as u64;
            let samples = uarg(3, 401);
            let warmup = uarg(4, 20);
            open_cell(&ctx, threads, gap, samples, warmup);
        }
        other => {
            eprintln!("unknown mode: {other:?}");
            std::process::exit(2);
        }
    }
}
