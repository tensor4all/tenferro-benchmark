//! QR gauge probe for tenferro-rs#3491.
//!
//! Measures one QR cell (`qr_with` or `qr_into`, `QrGauge::PositiveDiagonal`)
//! for a fixed shape/dtype/thread count and writes one TSV row per timed
//! repetition. Built inside the tenferro-rs checkout under test as an example
//! of `tenferro-linalg`, so it uses that revision's workspace lockfile.

use std::env;
use std::fs::{self, OpenOptions};
use std::hint::black_box;
use std::io::Write;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};

use num_complex::Complex64;
use tenferro_cpu::{CpuEngine, Pool};
use tenferro_linalg::{LinalgOps, Qr, QrGauge, QrOptions};
use tenferro_tensor::{Dest, Tensor};

type Res<T> = Result<T, Box<dyn std::error::Error>>;

struct Args {
    cell: String,
    threads: usize,
    sha: String,
    other_sha: String,
    tag: String,
    round: String,
    position: String,
    host: String,
    nproc: String,
    nproc_all: String,
    job_id: String,
    cpu_list: String,
    reps: usize,
    warmup: usize,
    tsv_out: String,
}

fn parse_args() -> Res<Args> {
    let mut map = std::collections::HashMap::new();
    let argv: Vec<String> = env::args().skip(1).collect();
    let mut i = 0;
    while i < argv.len() {
        let k = &argv[i];
        if !k.starts_with("--") || i + 1 >= argv.len() {
            return Err(format!("bad argument: {k}").into());
        }
        map.insert(k[2..].to_string(), argv[i + 1].clone());
        i += 2;
    }
    let get = |k: &str| -> Res<String> {
        map.get(k)
            .cloned()
            .ok_or_else(|| format!("missing --{k}").into())
    };
    let get_def = |k: &str, d: &str| map.get(k).cloned().unwrap_or_else(|| d.to_string());
    Ok(Args {
        cell: get("cell")?,
        threads: get("threads")?.parse()?,
        sha: get("sha")?,
        other_sha: get_def("other-sha", ""),
        tag: get("tag")?,
        round: get("round")?,
        position: get("position")?,
        host: get("host")?,
        nproc: get("nproc")?,
        nproc_all: get("nproc-all")?,
        job_id: get("job-id")?,
        cpu_list: get("cpu-list")?,
        reps: get_def("reps", "11").parse()?,
        warmup: get_def("warmup", "2").parse()?,
        tsv_out: get("tsv-out")?,
    })
}

#[derive(Clone, Copy)]
enum Op {
    QrWith,
    QrInto,
}

#[derive(Clone, Copy)]
enum Dtype {
    F64,
    C64,
}

struct CellSpec {
    op: Op,
    dtype: Dtype,
    m: usize,
    n: usize,
}

fn parse_cell(cell: &str) -> Res<CellSpec> {
    // e.g. qr_with/f64/256x128
    let parts: Vec<&str> = cell.split('/').collect();
    if parts.len() != 3 {
        return Err(format!("bad cell name: {cell}").into());
    }
    let op = match parts[0] {
        "qr_with" => Op::QrWith,
        "qr_into" => Op::QrInto,
        other => return Err(format!("unknown op: {other}").into()),
    };
    let dtype = match parts[1] {
        "f64" => Dtype::F64,
        "c64" => Dtype::C64,
        other => return Err(format!("unknown dtype: {other}").into()),
    };
    let mut dims = parts[2].split('x');
    let m: usize = dims
        .next()
        .ok_or("missing rows")?
        .parse()
        .map_err(|_| "bad rows")?;
    let n: usize = dims
        .next()
        .ok_or("missing cols")?
        .parse()
        .map_err(|_| "bad cols")?;
    if dims.next().is_some() || m < n || n == 0 {
        return Err(format!("bad shape: {}", parts[2]).into());
    }
    Ok(CellSpec { op, dtype, m, n })
}

fn fixture_f64(m: usize, n: usize) -> Res<Tensor> {
    let mut data = vec![0.0_f64; m * n];
    for col in 0..n {
        for row in 0..m {
            let i = row + m * col;
            let scale = 0.125 / m as f64;
            let off = ((row * 3 + col * 5 + 1) % 17) as f64 * scale;
            let diag = if row == col {
                2.0 + col as f64 / n as f64
            } else {
                0.0
            };
            data[i] = off + diag;
        }
    }
    Ok(Tensor::from_vec_col_major(vec![m, n], data)?)
}

fn fixture_c64(m: usize, n: usize) -> Res<Tensor> {
    let mut data = vec![Complex64::new(0.0, 0.0); m * n];
    for col in 0..n {
        for row in 0..m {
            let i = row + m * col;
            let scale = 0.125 / m as f64;
            let re = ((row * 3 + col * 5 + 1) % 17) as f64 * scale;
            let im = ((row * 7 + col * 11 + 3) % 13) as f64 * scale * 0.5;
            let diag = if row == col {
                Complex64::new(
                    2.0 + col as f64 / n as f64,
                    0.5 + 0.25 * ((col % 3) as f64),
                )
            } else {
                Complex64::new(0.0, 0.0)
            };
            data[i] = Complex64::new(re, im) + diag;
        }
    }
    Ok(Tensor::from_vec_col_major(vec![m, n], data)?)
}

fn validate_f64(a: &Tensor, q: &Tensor, r: &Tensor, m: usize, n: usize) -> Res<()> {
    let av = a.as_slice::<f64>()?;
    let qv = q.as_slice::<f64>()?;
    let rv = r.as_slice::<f64>()?;
    if q.shape() != [m, n] || r.shape() != [n, n] {
        return Err(format!("bad shapes q={:?} r={:?}", q.shape(), r.shape()).into());
    }
    let mut residual = 0.0_f64;
    for j in 0..n {
        for i in 0..m {
            let mut sum = 0.0_f64;
            for l in 0..n {
                sum += qv[i + m * l] * rv[l + n * j];
            }
            let d = (sum - av[i + m * j]).abs();
            if !d.is_finite() {
                return Err("non-finite reconstruction".into());
            }
            residual = residual.max(d);
        }
    }
    for j in 0..n {
        let d = rv[j + n * j];
        if !(d.is_finite() && d > 0.0) {
            return Err(format!("R diagonal not positive: {d}").into());
        }
    }
    if residual > 1e-8 {
        return Err(format!("reconstruction residual too large: {residual}").into());
    }
    Ok(())
}

fn validate_c64(a: &Tensor, q: &Tensor, r: &Tensor, m: usize, n: usize) -> Res<()> {
    let av = a.as_slice::<Complex64>()?;
    let qv = q.as_slice::<Complex64>()?;
    let rv = r.as_slice::<Complex64>()?;
    if q.shape() != [m, n] || r.shape() != [n, n] {
        return Err(format!("bad shapes q={:?} r={:?}", q.shape(), r.shape()).into());
    }
    let mut residual = 0.0_f64;
    for j in 0..n {
        for i in 0..m {
            let mut sum = Complex64::new(0.0, 0.0);
            for l in 0..n {
                sum += qv[i + m * l] * rv[l + n * j];
            }
            let d = (sum - av[i + m * j]).norm();
            if !d.is_finite() {
                return Err("non-finite reconstruction".into());
            }
            residual = residual.max(d);
        }
    }
    for j in 0..n {
        let d = rv[j + n * j];
        if !(d.re.is_finite() && d.im.is_finite() && d.re > 0.0 && d.im.abs() <= 1e-9 * d.norm()) {
            return Err(format!("R diagonal not positive-real: {d}").into());
        }
    }
    if residual > 1e-7 {
        return Err(format!("reconstruction residual too large: {residual}").into());
    }
    Ok(())
}

fn allowed_cpus() -> Vec<usize> {
    let status = fs::read_to_string("/proc/self/status").unwrap_or_default();
    let list = status
        .lines()
        .find_map(|l| l.strip_prefix("Cpus_allowed_list:"))
        .map(|s| s.trim().to_string())
        .unwrap_or_default();
    let mut out = Vec::new();
    for part in list.split(',') {
        if let Some((lo, hi)) = part.split_once('-') {
            if let (Ok(lo), Ok(hi)) = (lo.parse::<usize>(), hi.parse::<usize>()) {
                out.extend(lo..=hi);
            }
        } else if let Ok(cpu) = part.parse::<usize>() {
            out.push(cpu);
        }
    }
    if out.is_empty() {
        out.push(0);
    }
    out
}

fn read_sysfs(path: &str) -> String {
    fs::read_to_string(path)
        .map(|s| s.trim().to_string())
        .unwrap_or_else(|_| "unknown".to_string())
}

fn read_freq_khz(cpus: &[usize]) -> Option<u64> {
    let mut max = 0_u64;
    let mut any = false;
    for &cpu in cpus {
        if let Ok(s) = fs::read_to_string(format!(
            "/sys/devices/system/cpu/cpu{cpu}/cpufreq/scaling_cur_freq"
        )) {
            if let Ok(v) = s.trim().parse::<u64>() {
                any = true;
                max = max.max(v);
            }
        }
    }
    if any {
        Some(max)
    } else {
        None
    }
}

fn median(v: &mut [f64]) -> f64 {
    if v.is_empty() {
        return 0.0;
    }
    v.sort_by(|a, b| a.total_cmp(b));
    let n = v.len();
    if n % 2 == 0 {
        (v[n / 2 - 1] + v[n / 2]) / 2.0
    } else {
        v[n / 2]
    }
}

fn main() -> Res<()> {
    let args = parse_args()?;
    let spec = parse_cell(&args.cell)?;
    let options = QrOptions::default().gauge(QrGauge::PositiveDiagonal);

    let pool = Pool::builder()
        .threads(args.threads)
        .build()
        .map_err(|e| format!("build pool: {e}"))?;
    let mut engine = CpuEngine::new(pool);
    if engine.num_threads() != args.threads {
        return Err(format!(
            "engine threads {} != requested {}",
            engine.num_threads(),
            args.threads
        )
        .into());
    }

    let (a, mut q_dest, mut r_dest) = match spec.dtype {
        Dtype::F64 => {
            let a = fixture_f64(spec.m, spec.n)?;
            let q = Tensor::from_vec_col_major(vec![spec.m, spec.n], vec![0.0_f64; spec.m * spec.n])?;
            let r = Tensor::from_vec_col_major(vec![spec.n, spec.n], vec![0.0_f64; spec.n * spec.n])?;
            (a, q, r)
        }
        Dtype::C64 => {
            let a = fixture_c64(spec.m, spec.n)?;
            let z = Complex64::new(0.0, 0.0);
            let q = Tensor::from_vec_col_major(
                vec![spec.m, spec.n],
                vec![z; spec.m * spec.n],
            )?;
            let r = Tensor::from_vec_col_major(vec![spec.n, spec.n], vec![z; spec.n * spec.n])?;
            (a, q, r)
        }
    };

    // Untimed validation of both public paths and agreement between them.
    let qr_alloc = a.qr_with(&options, &mut engine)?;
    a.qr_into(
        &options,
        &mut engine,
        Qr {
            q: Dest::overwrite(&mut q_dest),
            r: Dest::overwrite(&mut r_dest),
        },
    )?;
    match spec.dtype {
        Dtype::F64 => {
            validate_f64(&a, &qr_alloc.q, &qr_alloc.r, spec.m, spec.n)?;
            validate_f64(&a, &q_dest, &r_dest, spec.m, spec.n)?;
            let q1 = qr_alloc.q.as_slice::<f64>()?;
            let q2 = q_dest.as_slice::<f64>()?;
            let r1 = qr_alloc.r.as_slice::<f64>()?;
            let r2 = r_dest.as_slice::<f64>()?;
            let dq = q1.iter().zip(q2).map(|(x, y)| (x - y).abs()).fold(0.0_f64, f64::max);
            let dr = r1.iter().zip(r2).map(|(x, y)| (x - y).abs()).fold(0.0_f64, f64::max);
            if dq > 1e-9 || dr > 1e-9 {
                return Err(format!("qr_with/qr_into disagree: dq={dq} dr={dr}").into());
            }
        }
        Dtype::C64 => {
            validate_c64(&a, &qr_alloc.q, &qr_alloc.r, spec.m, spec.n)?;
            validate_c64(&a, &q_dest, &r_dest, spec.m, spec.n)?;
            let q1 = qr_alloc.q.as_slice::<Complex64>()?;
            let q2 = q_dest.as_slice::<Complex64>()?;
            let r1 = qr_alloc.r.as_slice::<Complex64>()?;
            let r2 = r_dest.as_slice::<Complex64>()?;
            let dq = q1.iter().zip(q2).map(|(x, y)| (x - y).norm()).fold(0.0_f64, f64::max);
            let dr = r1.iter().zip(r2).map(|(x, y)| (x - y).norm()).fold(0.0_f64, f64::max);
            if dq > 1e-8 || dr > 1e-8 {
                return Err(format!("qr_with/qr_into disagree: dq={dq} dr={dr}").into());
            }
        }
    }
    drop(qr_alloc);

    let cpus = allowed_cpus();
    let stop = Arc::new(AtomicBool::new(false));
    let samples = Arc::new(Mutex::new(Vec::<f64>::new()));
    let stop_clone = Arc::clone(&stop);
    let samples_clone = Arc::clone(&samples);
    let cpus_sampler = cpus.clone();
    let sampler = thread::spawn(move || {
        while !stop_clone.load(Ordering::Relaxed) {
            if let Some(khz) = read_freq_khz(&cpus_sampler) {
                samples_clone
                    .lock()
                    .unwrap()
                    .push(khz as f64 / 1000.0);
            }
            thread::sleep(Duration::from_millis(20));
        }
    });

    let mut direct_freq = Vec::<f64>::new();
    if let Some(khz) = read_freq_khz(&cpus) {
        direct_freq.push(khz as f64 / 1000.0);
    }
    let mut times_ns = Vec::with_capacity(args.reps);
    for rep in 0..args.reps + args.warmup {
        if let Some(khz) = read_freq_khz(&cpus) {
            direct_freq.push(khz as f64 / 1000.0);
        }
        let t0 = Instant::now();
        match (spec.op, spec.dtype) {
            (Op::QrWith, Dtype::F64) | (Op::QrWith, Dtype::C64) => {
                let out = a.qr_with(&options, &mut engine)?;
                let elapsed = t0.elapsed();
                black_box(&out);
                if rep >= args.warmup {
                    times_ns.push(elapsed.as_nanos() as f64);
                }
            }
            (Op::QrInto, Dtype::F64) | (Op::QrInto, Dtype::C64) => {
                a.qr_into(
                    &options,
                    &mut engine,
                    Qr {
                        q: Dest::overwrite(&mut q_dest),
                        r: Dest::overwrite(&mut r_dest),
                    },
                )?;
                let elapsed = t0.elapsed();
                match spec.dtype {
                    Dtype::F64 => {
                        black_box(q_dest.as_slice::<f64>()?);
                        black_box(r_dest.as_slice::<f64>()?);
                    }
                    Dtype::C64 => {
                        black_box(q_dest.as_slice::<Complex64>()?);
                        black_box(r_dest.as_slice::<Complex64>()?);
                    }
                }
                if rep >= args.warmup {
                    times_ns.push(elapsed.as_nanos() as f64);
                }
            }
        }
        if let Some(khz) = read_freq_khz(&cpus) {
            direct_freq.push(khz as f64 / 1000.0);
        }
    }
    stop.store(true, Ordering::Relaxed);
    let _ = sampler.join();

    let mut freq_vals = samples.lock().unwrap().clone();
    freq_vals.extend(direct_freq);
    let freq_samples = freq_vals.len();
    let mhz_min = freq_vals.iter().copied().fold(f64::INFINITY, f64::min);
    let mhz_max = freq_vals.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let mhz_med = median(&mut freq_vals);
    let (mhz_min, mhz_max) = if freq_samples == 0 {
        (0.0, 0.0)
    } else {
        (mhz_min, mhz_max)
    };

    let governor = read_sysfs("/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor");
    let boost = read_sysfs("/sys/devices/system/cpu/cpu0/cpufreq/boost");

    let header = "revision\tother_revision\tside\tround\tposition\tcell\top\tdtype\tshape\tthreads\tengine_threads\trep\tns\tmhz_median\tmhz_min\tmhz_max\tfreq_samples\thost\tnproc\tnproc_all\tgovernor\tboost\tjob\tcpu_list\n";
    let new_file = !std::path::Path::new(&args.tsv_out).exists();
    let mut f = OpenOptions::new()
        .create(true)
        .append(true)
        .open(&args.tsv_out)?;
    if new_file {
        f.write_all(header.as_bytes())?;
    }
    let op_name = match spec.op {
        Op::QrWith => "qr_with",
        Op::QrInto => "qr_into",
    };
    let dtype_name = match spec.dtype {
        Dtype::F64 => "f64",
        Dtype::C64 => "c64",
    };
    let shape = format!("{}x{}", spec.m, spec.n);
    for (rep, ns) in times_ns.iter().enumerate() {
        writeln!(
            f,
            "{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{:.1}\t{:.1}\t{:.1}\t{:.1}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}",
            args.sha,
            args.other_sha,
            args.tag,
            args.round,
            args.position,
            args.cell,
            op_name,
            dtype_name,
            shape,
            args.threads,
            engine.num_threads(),
            rep,
            ns,
            mhz_med,
            mhz_min,
            mhz_max,
            freq_samples,
            args.host,
            args.nproc,
            args.nproc_all,
            governor,
            boost,
            args.job_id,
            args.cpu_list
        )?;
    }
    f.flush()?;
    Ok(())
}
